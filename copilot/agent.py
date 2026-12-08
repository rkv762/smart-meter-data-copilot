"""The copilot: a tool-calling loop where the LLM may only act through guarded SQL.

Talks to any tool-calling model through an OpenAI-compatible chat completions API (OpenRouter or Gemini).
"""
import json
import os
import re
import time
from dataclasses import dataclass, field

from . import config, db, semantic
from .audit import AuditLog
from .sqlguard import GuardError, SqlError, run_query

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_sql",
            "description": ("Run ONE read-only DuckDB SELECT against the allowed views and get the rows back. "
                            "Blocked queries return a policy error; fix and retry within the rules."),
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {"type": "string", "description": "A single SELECT or WITH query."},
                    "purpose": {"type": "string", "description": "One short phrase: what this query establishes."},
                },
                "required": ["sql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "describe_view",
            "description": "Show the columns and 3 sample rows of one allowed view.",
            "parameters": {
                "type": "object",
                "properties": {"view": {"type": "string", "enum": sorted(db.ALLOWED_VIEWS)}},
                "required": ["view"],
            },
        },
    },
]


class MissingApiKey(RuntimeError):
    pass


DAILY_CAP = re.compile(r"per[-_ ]?day|daily|PerDay", re.I)
RETRY_HINT = re.compile(r"retry(?:Delay)?\W{0,6}(?:in\W{0,3})?(\d+(?:\.\d+)?)\s*s", re.I)


def error_text(e: Exception) -> str:
    """The provider's error body, which the SDK's short message often hides (Gemini sends a JSON list)."""
    resp = getattr(e, "response", None)
    try:
        body = resp.text if resp is not None else ""
    except Exception:  # noqa: BLE001
        body = ""
    return f"{e} {body}".replace("\n", " ")[:4000]


def brief_error(e: Exception) -> str:
    """Short, human-readable error: for quota errors name the quota, its limit and when it resets."""
    text = error_text(e)
    qid = re.search(r'"quotaId":\s*"([^"]+)"', text)
    qval = re.search(r'"quotaValue":\s*"?(\d+)', text)
    delay = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', text)
    if qid or delay:
        bits = [f"quota {qid.group(1)}" if qid else "quota exceeded"]
        if qval:
            bits.append(f"limit {qval.group(1)}")
        if delay:
            bits.append(f"provider says retry in {float(delay.group(1)) / 3600:.1f}h")
        return f"HTTP {getattr(e, 'status_code', '?')}: " + ", ".join(bits)
    return text[:400]


def retry_delay(e: Exception, text: str, attempt: int) -> float:
    """Seconds to wait before retrying a 429: provider hint if given, else exponential backoff; capped at 65s."""
    hdr = getattr(getattr(e, "response", None), "headers", None)
    for cand in ((hdr or {}).get("retry-after") if hdr else None,):
        try:
            return min(float(cand), 65) + 1
        except (TypeError, ValueError):
            pass
    m = RETRY_HINT.search(text)
    if m:
        return min(float(m.group(1)), 65) + 1
    return min(5 * (2 ** attempt), 60)


class LLMError(RuntimeError):
    """The LLM provider call itself failed (auth, credits, unknown model, no tool support, rate limit...)."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


@dataclass
class AgentResult:
    answer: str
    queries: list[dict] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    latency_s: float = 0.0
    audit_id: str = ""
    model: str = ""
    steps: int = 0
    status: str = "ok"


class Copilot:
    def __init__(self, client=None, model: str | None = None, db_path=None, audit: AuditLog | None = None):
        self._client = client
        self.model = model or config.MODEL
        self.db_path = db_path
        self.audit = audit or AuditLog()
        self.system = semantic.system_prompt()

    @property
    def client(self):
        if self._client is None:
            cfg = config.llm_settings()
            key = os.environ.get(cfg["key_env"])
            if not key:
                raise MissingApiKey(f"Set {cfg['key_env']} (see .env.example) to use the copilot with provider '{cfg['name']}'.")
            from openai import OpenAI
            self._client = OpenAI(base_url=cfg["base_url"], api_key=key, default_headers=cfg["headers"] or None,
                                  max_retries=0)   # all retrying is done in _create so waits are visible and testable
        return self._client

    def _create(self, messages):
        """Call the provider; wait out per-minute 429s, but fail fast on daily caps."""
        for attempt in range(6):
            try:
                return self.client.chat.completions.create(
                    model=self.model, max_tokens=config.MAX_TOKENS, messages=messages, tools=TOOLS, tool_choice="auto")
            except MissingApiKey:
                raise
            except Exception as e:  # noqa: BLE001
                code = getattr(e, "status_code", None)
                transient = (code is not None and code >= 500) or type(e).__name__ in ("APIConnectionError", "APITimeoutError")
                if attempt < 5 and code == 429:
                    text = error_text(e)
                    if DAILY_CAP.search(text):
                        raise                      # a daily cap will not clear by waiting a minute
                    time.sleep(retry_delay(e, text, attempt))
                    continue
                if attempt < 3 and transient:
                    time.sleep(min(2 * (2 ** attempt), 20))
                    continue
                raise

    def _complete(self, messages):
        """One chat completion. Some providers answer HTTP 200 with an error body and no choices: retry, then fail clearly."""
        last = None
        for attempt in range(3):
            resp = self._create(messages)
            if getattr(resp, "choices", None):
                return resp
            last = getattr(resp, "error", None) or (getattr(resp, "model_extra", None) or {}).get("error") or "empty response"
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
        code = last.get("code") if isinstance(last, dict) else getattr(last, "code", None)
        raise LLMError(f"{config.llm_settings()['name']} returned no choices for model '{self.model}': {last}. "
                       "Free/upstream models can be rate-limited; retry later or switch COPILOT_MODEL.",
                       code if isinstance(code, int) else None)

    @staticmethod
    def _echo_call(c) -> dict:
        d = {"id": c.id, "type": "function",
             "function": {"name": c.function.name, "arguments": c.function.arguments or "{}"}}
        extra = (getattr(c, "model_extra", None) or {}).get("extra_content")   # e.g. Gemini thought signature
        if extra:
            d["extra_content"] = extra
        return d

    # -- tools -------------------------------------------------------------
    def _run_tool(self, name: str, args: dict, queries: list[dict]) -> str:
        if name == "describe_view":
            args = {"sql": f"SELECT * FROM {args.get('view', '')} LIMIT 3", "purpose": "describe_view"}
        elif name != "run_sql":
            return json.dumps({"error": f"unknown tool {name}"})

        rec = {"sql": args.get("sql", ""), "purpose": args.get("purpose", ""), "status": "ok"}
        queries.append(rec)
        try:
            res = run_query(args.get("sql", ""), self.db_path)
        except GuardError as e:
            rec.update(status="blocked", code=e.code, row_count=0)
            return json.dumps({"error": f"policy_violation ({e.code}): {e.message}"})
        except SqlError as e:
            rec.update(status="sql_error", code="sql_error", row_count=0)
            return json.dumps({"error": f"sql_error: {e}"})
        rec.update(row_count=res.row_count, ms=res.elapsed_ms, rows=res.rows, columns=res.columns)
        shown = res.rows[: config.ROWS_TO_MODEL]
        return json.dumps({
            "columns": res.columns, "rows": shown, "row_count": res.row_count,
            "shown": len(shown), "truncated": res.truncated or len(shown) < res.row_count,
        })

    # -- main loop ---------------------------------------------------------
    def ask(self, question: str, user: str = "cli") -> AgentResult:
        t0 = time.time()
        queries: list[dict] = []
        usage = {"input_tokens": 0, "output_tokens": 0}
        messages = [{"role": "system", "content": self.system},
                    {"role": "user", "content": question}]
        answer, status, steps = "", "ok", 0

        for steps in range(1, config.MAX_TOOL_STEPS + 1):
            try:
                resp = self._complete(messages)
            except MissingApiKey:
                raise
            except Exception as e:  # noqa: BLE001 - surface provider errors with a hint
                raise LLMError(f"{config.llm_settings()['name']} call failed for model '{self.model}': {brief_error(e)}. "
                               f"Check {config.llm_settings()['key_env']}, credits/quota, the model name, and that the model supports tool calling.",
                               getattr(e, "status_code", None)) from e
            u = getattr(resp, "usage", None)
            if u is not None:
                usage["input_tokens"] += getattr(u, "prompt_tokens", 0) or 0
                usage["output_tokens"] += getattr(u, "completion_tokens", 0) or 0
            choice = resp.choices[0]
            msg = choice.message
            calls = getattr(msg, "tool_calls", None) or []
            if not calls:
                answer = (msg.content or "").strip()
                if not answer:   # reasoning models can spend the whole token cap thinking
                    status = "truncated" if getattr(choice, "finish_reason", None) == "length" else "empty_answer"
                    answer = ("The model returned no answer"
                              + (" (it hit the token limit; raise COPILOT_MAX_TOKENS)." if status == "truncated" else "."))
                break
            messages.append({
                "role": "assistant", "content": msg.content or "",
                "tool_calls": [self._echo_call(c) for c in calls]})
            for c in calls:
                try:
                    args = json.loads(c.function.arguments or "{}")
                    if not isinstance(args, dict):
                        raise ValueError("arguments must be a JSON object")
                    content = self._run_tool(c.function.name, args, queries)
                except (ValueError, json.JSONDecodeError) as e:
                    content = json.dumps({"error": f"bad_tool_arguments: {e}"})
                messages.append({"role": "tool", "tool_call_id": c.id, "content": content})
        else:
            status = "step_limit"
            answer = "I could not finish within the step limit. Try narrowing the question."

        latency = time.time() - t0
        audit_id = self.audit.record(user=user, question=question, queries=queries, model=self.model,
                                     usage=usage, status=status, latency_s=latency)
        return AgentResult(answer=answer, queries=queries, usage=usage, latency_s=latency,
                           audit_id=audit_id, model=self.model, steps=steps, status=status)
