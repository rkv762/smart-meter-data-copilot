PY=.venv/bin/python

setup:      ## create venv and install dependencies
	python3 -m venv .venv && $(PY) -m pip install -q -r requirements.txt
data:       ## (re)generate the synthetic dataset (~12 s, deterministic)
	$(PY) -m copilot.cli generate
test:       ## unit tests: guard, privacy, data sanity, agent loop (no API key needed)
	$(PY) -m pytest -q
gold:       ## verify every gold SQL in the eval set runs (free)
	$(PY) -m copilot.cli eval --gold-only
eval:       ## run the full eval with the LLM (needs OPENROUTER_API_KEY)
	$(PY) -m copilot.cli eval
serve:      ## HTTP API on :8000  (docs at /docs)
	$(PY) -m uvicorn copilot.api:app --reload
ask:        ## usage: make ask Q="Which DTs are overloaded?"
	$(PY) -m copilot.cli ask "$(Q)" --show-sql
