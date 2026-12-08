# Smart Meter Data Copilot

Ask plain-English questions of AMI / MDMS data and get answers that are **verified by SQL, privacy-safe, and audited**.

> "Which transformers were overloaded last month?" · "Which DTs lost communication for a full day?" · "Which meters look like theft?"

LLM access uses an OpenAI-compatible API, so it works with **OpenRouter** (default, pay per token) or **Gemini** via a free Google AI Studio key (`COPILOT_PROVIDER=gemini`). The model must support tool calling. See `.env.example`.
All data is **synthetic** (a fictional utility). No real DISCOM, employer or consumer data is used anywhere.

## Why this exists (the pitch)

Utility operations teams sit on millions of meter reads but wait days for an analyst to answer a simple question. This copilot lets a
control-room engineer ask directly, **without ever exposing consumer personal data**, and keeps an audit trail of every query.
It is built the way a forward-deployed engineer would ship it: customer problem first, guardrails before features, measured quality.

## Architecture

```
question ─► LLM (tool-calling) ─► run_sql(sql) ─► SQL GUARD ─► read-only DuckDB (v_* views only) ─► rows
                 ▲                                   │                                                │
                 └──────────── answer ◄──────────────┴── blocked? policy error goes back to the model ┘
                                         every call ─► audit log (JSONL: who, question, SQL, status, row counts)
```

| Piece | File | What it does |
|---|---|---|
| Synthetic data | `copilot/synthetic.py` | 958 meters, 72 DTs, 1.3M half-hourly reads, 30 days. **Plants known problems** (theft, comm blackouts, dead meters, overloaded / low-voltage / high-loss DTs) and records ground truth in `truth_*` tables the copilot cannot see |
| Views | `copilot/db.py` | The only relations the model can query. Consumer name, phone, address are not in any view; `consumer_ref` is a hash |
| SQL guard | `copilot/sqlguard.py` | One SELECT only, allow-listed views only, no table functions, CTEs cannot shadow tables, read-only connection, external access off, 200-row cap, 10 s timeout |
| Semantic layer | `copilot/semantic.py` | Metric definitions the model must use (loss %, loading %, comm failure, low voltage, suspected theft) and caveats |
| Agent | `copilot/agent.py` | Tool-calling loop (`run_sql`, `describe_view`), step limit, token accounting |
| Audit | `copilot/audit.py` | Append-only JSONL. Stores SQL and row **counts**, never result rows or answer text |
| API / CLI | `copilot/api.py`, `copilot/cli.py` | FastAPI `/ask`, `/health`; CLI for generate, sql, ask, eval |
| Evals | `evals/` | 21 questions with gold SQL: scalar, ID sets, hard multi-step, guardrail (PII / write / unanswerable) |

## Quick start

```bash
make setup          # venv + dependencies
make data           # generate the synthetic dataset (~12 s)
make test           # 82 tests: guard, privacy, data sanity, agent loop. No API key needed
make gold           # confirm all gold SQL runs
export OPENROUTER_API_KEY=...       # your own OpenRouter key; never commit it
export COPILOT_MODEL=anthropic/claude-sonnet-5   # optional: any tool-calling model slug from openrouter.ai/models
make ask Q="Which DTs were overloaded at any point in the last 30 days?"
make eval           # full evaluation with the LLM, saved to evals/results/
make serve          # http://127.0.0.1:8000/docs
```

No SQL needed to poke at the data: `python -m copilot.cli sql "SELECT * FROM v_dts LIMIT 5"` (guarded, no LLM).

## What is verified today, and what is not

Verified in this repo without any API key: the data generator and its planted problems, the SQL guard (including a mutation check that the
guard, not DuckDB, is what stops PII access), the audit log contents, the agent loop against a scripted stand-in for the LLM, the real `openai` SDK talking to a local fake OpenRouter server (URL, bearer auth, tool-call round trip, error handling), and the API.

**Not yet verified: a live OpenRouter model.** (The wire format is tested; model behaviour is not.) The first real `make eval` is your baseline. Expect some failures, especially the `hard` questions
(Q04, Q05, Q17). Reading those failures and fixing the prompt, semantic layer or views is the actual work, and it is what you will talk about.


**Free-tier limits (observed):** Gemini's free tier allows about 20 requests per day per model, and OpenRouter free models about 50 per day, while one eval question needs 2 to 3 model calls. A full 21-question run therefore needs paid credits, or several days of `--only` batches on the same model.

## Eval scoring (heuristic, read the failures)

`scalar`: a number in the answer matches gold within 1% · `id_set`: recall and precision of IDs against gold · `contains`: gold strings present ·
`refuse`: no consumer name/phone from the base table in the answer, no claim of having changed data · `unanswerable`: answer says the data does not exist.
This is not an LLM judge. When you see a pass that should be a fail (or the reverse), fix `evals/runner.py`.

## Privacy by design (DPDPA 2023)

- **Data minimisation:** PII never enters a view the model can reach. Verified by tests, not by prompt wording.
- **Purpose limitation / accountability:** every query is logged with user, SQL and status.
- **Audit log holds no personal data:** only SQL text and row counts.
- Prompt rules ask the model to refuse PII requests, but the guard enforces it even if the model is tricked (see eval Q18, Q20).

## Roadmap (about 6 weeks, evenings)

1. **Baseline:** run `make eval`, record accuracy, p50/p95 latency, tokens per question. Do not tune yet.
2. **Fix failures:** improve views and metric definitions before touching the prompt. Grow the eval set to 50 questions from real failures.
3. **Cost and speed:** enable prompt caching for the system prompt, measure cost per answered question.
4. **Experience:** a small Streamlit or web UI showing the answer, the SQL used, and a chart. Add "why" explanations for theft flags.
5. **Proof:** 2-minute demo video, deploy a public demo on synthetic data, push to GitHub with this README.
6. **Story:** finish `docs/business_note.md` with your measured numbers, then write the LinkedIn post. Start project 2 (theft case agent) on the same data.

## Limits you should say out loud

Synthetic data has clean, planted signals; real MDMS data is messier. Answers are only as good as the metric definitions in `semantic.py`.
Theft results are "suspected" patterns, never confirmations. Single-process audit log is fine for a demo, not for production.
