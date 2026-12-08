# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Smart Meter Data Copilot: natural-language questions over **synthetic** AMI/MDMS data, answered by an LLM that can only act through a guarded, read-only SQL tool, with an audit trail. See `README.md` for the pitch and roadmap; this file covers what you need to change the code safely.

## Commands

All via the project venv (`.venv/bin/python`); `make` targets wrap these.

```bash
make setup                      # venv + deps
make data                       # regenerate synthetic DuckDB (~12 s, deterministic, seed 42)
make test                       # full suite (~10 s, no API key, no network)
.venv/bin/python -m pytest tests/test_sqlguard.py -q                    # one file
.venv/bin/python -m pytest tests/test_openrouter_wire.py::test_daily_cap_429_fails_fast_without_waiting -q   # one test
make gold                       # every eval gold SQL runs through the guard and is non-empty (free)
.venv/bin/python -m copilot.cli sql "SELECT * FROM v_dts LIMIT 5"       # guarded SQL, no LLM
make ask Q="Which DTs were overloaded?"                                  # needs a provider key (see below)
.venv/bin/python -m copilot.cli eval [--only Q05,Q06] [--limit N]        # live eval; resumable via --only
make serve                      # FastAPI on :8000 (/ask, /health)
.venv/bin/python scripts/use_gemini.py [--back]   # switch .env between Gemini and OpenRouter; key entered hidden or reused
```

No linter or formatter is configured.

## Architecture (the parts that span files)

**Request path:** `agent.Copilot.ask` -> `_complete`/`_create` (provider call + all retries) -> tool call -> `_run_tool` -> `sqlguard.run_query` -> read-only DuckDB over `v_*` views -> result back to the model -> final text. `audit.AuditLog` writes one JSONL line per question: SQL text, status and row *counts* only, never result rows or answer text (keep it that way; it is a privacy property that tests assert).

**The security boundary is `sqlguard.validate`, not the prompt.** It parses with DuckDB's `json_serialize_sql` (a real AST, not regex) and allows exactly one SELECT whose relations are all in `db.ALLOWED_VIEWS`; table functions, schema qualifiers, and CTE names that shadow real tables/views are rejected. Execution also uses a read-only connection with `enable_external_access=False`, a 200-row cap and a timeout. Base tables are unreachable: `consumers` holds synthetic PII, `truth_*` holds eval ground truth, `meta` is internal. Adding a view means updating `db.ALLOWED_VIEWS`, `db.VIEW_DDL`, `semantic.VIEWS`, and the view list in `tests/test_sqlguard.py::test_view_columns_expose_no_pii`.

**Synthetic data (`synthetic.py`)** is deterministic and frozen in time (`config.DATA_AS_OF` = 2026-09-30 is "today"). It plants known problems (theft meters, comm blackouts, dead meters, overloaded / low-voltage / high-loss DTs) and records them in `truth_*` tables. `tests/test_synthetic.py` and the eval gold answers depend on those exact plants, so changing the generator or seed changes expected answers.

**`semantic.py` is the model's whole knowledge of the data**: view docs, metric definitions, date and timestamp rules. When an eval question fails, fix it here (or in the views) before touching anything else. Example already learned: `ts <= DATE 'x'` silently drops day x, hence the explicit `CAST(ts AS DATE)` rule.

**Providers:** one OpenAI-compatible code path. `config.llm_settings()` picks OpenRouter (`OPENROUTER_API_KEY`) or Gemini (`COPILOT_PROVIDER=gemini`, `GEMINI_API_KEY`) and is read at call time. `config` loads `.env` at import (real environment variables win, empty values ignored). The OpenAI client is created with `max_retries=0` on purpose: `_create` owns all retrying (waits out per-minute 429s using the provider's hint, fails fast on daily caps, short retries on 5xx/connection errors). Gemini 3 tool calls carry `extra_content` thought signatures that `_echo_call` must send back; do not strip it.

**Evals (`evals/`)**: `questions.yaml` rows have `type` (scalar, id_set, contains, refuse, unanswerable) and usually `gold_sql`; `runner.score` is a heuristic, not an LLM judge. The runner never loses completed work: it saves partial results on provider errors or Ctrl+C, stops on 401/402/403/429 and prints the exact `--only` command to resume. Results land in `evals/results/` (git-ignored) and include each answer and its SQL.

## Testing conventions

- Tests are hermetic: `tests/conftest.py` sets `COPILOT_NO_DOTENV=1` and clears provider/model/key env vars before `copilot` is imported. Never make a test depend on the developer's `.env`.
- The session-scoped `db_path` fixture builds a fresh dataset; pass it to `run_query(sql, db_path)` or `Copilot(db_path=...)`. Code that reads `config.DB_PATH` needs `monkeypatch.setattr(config, "DB_PATH", db_path)`.
- LLM behaviour is tested two ways: `StubClient` in `conftest.py` (OpenAI response shape, scripted) and `tests/test_openrouter_wire.py`, which drives the real `openai` SDK against a local fake HTTP server. Patch `copilot.agent.time.sleep` to test retries without waiting.

## Gotchas

- Free tiers are small (observed): Gemini about 20 requests/day per model, OpenRouter free models about 50/day, and one eval question needs 2-3 calls. Model names get retired (`gemini-2.5-flash` is gone for new keys); list valid names from the provider's `/models` endpoint instead of guessing. Reasoning models can spend the whole `COPILOT_MAX_TOKENS` thinking and return empty text, surfaced as status `truncated`.
- `.env` holds real API keys: git-ignored and mode 600. Never print, log, or echo keys; check format and length only. `scripts/use_gemini.py` edits `.env` without showing the key.
- `README.md` quotes a hand-maintained test count; update it when the suite grows.
