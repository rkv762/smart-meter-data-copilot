"""Central configuration. Everything is overridable through environment variables."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    """Minimal .env reader (no dependency). Real environment variables win; empty values are ignored."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip().strip('"').strip("'")
        if key and val:
            os.environ.setdefault(key, val)


if not os.environ.get("COPILOT_NO_DOTENV"):      # tests set this so they never depend on a developer's local keys
    _load_dotenv(ROOT / ".env")   # .env is git-ignored; copy .env.example to .env and add your key there

DB_PATH = Path(os.environ.get("COPILOT_DB", ROOT / "data" / "meter_copilot.duckdb"))
AUDIT_PATH = Path(os.environ.get("COPILOT_AUDIT", ROOT / "audit" / "audit_log.jsonl"))

# LLM access uses the OpenAI-compatible chat API, so one code path serves several providers.
#   COPILOT_PROVIDER=openrouter (default)  key: OPENROUTER_API_KEY   many models, pay per token
#   COPILOT_PROVIDER=gemini                key: GEMINI_API_KEY       Google AI Studio key; Flash models have a free tier
# The model must support tool calling. Override with COPILOT_MODEL (OpenRouter slug, or a Gemini model name).
OPENROUTER_BASE_URL = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
GEMINI_BASE_URL = os.environ.get("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
PROVIDER = os.environ.get("COPILOT_PROVIDER", "openrouter").strip().lower()
_DEFAULT_MODEL = {"openrouter": "anthropic/claude-sonnet-5", "gemini": "gemini-3.5-flash"}.get(PROVIDER, "anthropic/claude-sonnet-5")
MODEL = os.environ.get("COPILOT_MODEL", _DEFAULT_MODEL)


def llm_settings() -> dict:
    """Read at call time so tests (and .env changes) can switch provider."""
    if PROVIDER == "gemini":
        return {"name": "gemini", "base_url": GEMINI_BASE_URL, "key_env": "GEMINI_API_KEY", "headers": {}}
    return {"name": "openrouter", "base_url": OPENROUTER_BASE_URL, "key_env": "OPENROUTER_API_KEY",
            "headers": {"X-Title": "Smart Meter Data Copilot"}}


# Answers are short. OpenRouter reserves credit for the full cap, so a low cap avoids 402s on small balances.
MAX_TOKENS = int(os.environ.get("COPILOT_MAX_TOKENS", "800"))
MAX_TOOL_STEPS = int(os.environ.get("COPILOT_MAX_STEPS", "8"))

# Query guard limits
MAX_ROWS = 200            # rows returned from any single query
ROWS_TO_MODEL = 50        # rows shown to the LLM (rest are summarised)
QUERY_TIMEOUT_S = 10.0

# Synthetic dataset is frozen in time so eval answers are reproducible.
DATA_START = "2026-09-01"
DATA_DAYS = 30
DATA_AS_OF = "2026-09-30"   # last day with data; "today" for the copilot
SEED = 42
