"""Drives the REAL openai SDK (as configured for OpenRouter) against a local fake OpenRouter server.

Proves the production wire format without a key or network: URL, bearer auth, request body, tool-call round trip,
and how provider errors surface. The only thing it cannot prove is that a specific hosted model behaves well.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from copilot import config
from copilot.agent import Copilot, LLMError
from copilot.audit import AuditLog


def completion(content=None, tool_calls=None, pt=10, ct=5):
    msg = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {"id": "gen-1", "object": "chat.completion", "created": 0, "model": "vendor/model-x",
            "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if tool_calls else "stop"}],
            "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}}


def call(cid, name, args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}


@pytest.fixture
def fake_openrouter(monkeypatch):
    state = {"requests": [], "script": [], "status": 200}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["requests"].append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body})
            status = state["status"]
            if status != 200:
                payload = {"error": {"message": "No endpoints found that support tool use", "code": status}}
            else:
                item = state["script"].pop(0) if len(state["script"]) > 1 else state["script"][0]
                status, payload = item if isinstance(item, tuple) else (200, item)
            raw = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(config, "OPENROUTER_BASE_URL", f"http://127.0.0.1:{srv.server_port}/api/v1")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")
    yield state
    srv.shutdown()


def cop(db_path, tmp_path):
    return Copilot(model="vendor/model-x", db_path=db_path, audit=AuditLog(tmp_path / "a.jsonl"))


def test_full_round_trip_over_the_wire(fake_openrouter, db_path, tmp_path):
    fake_openrouter["script"] = [
        completion(tool_calls=[call("call_abc", "run_sql",
                                    json.dumps({"sql": "SELECT count(*) AS n FROM v_meters", "purpose": "count"}))]),
        completion(content="There are 958 meters.", pt=30, ct=8),
    ]
    r = cop(db_path, tmp_path).ask("How many meters?", user="wire")

    assert r.answer == "There are 958 meters." and r.status == "ok" and r.steps == 2
    assert r.usage == {"input_tokens": 40, "output_tokens": 13}
    assert r.queries[0]["rows"] == [[958]]

    first, second = fake_openrouter["requests"]
    assert first["path"] == "/api/v1/chat/completions"
    assert first["headers"]["authorization"] == "Bearer sk-or-test-key"
    assert first["headers"]["x-title"] == "Smart Meter Data Copilot"
    b = first["body"]
    assert b["model"] == "vendor/model-x" and b["tool_choice"] == "auto" and b["max_tokens"] == config.MAX_TOKENS
    assert [m["role"] for m in b["messages"]] == ["system", "user"]
    assert {t["function"]["name"] for t in b["tools"]} == {"run_sql", "describe_view"}
    assert all(t["type"] == "function" for t in b["tools"])

    # second request carries the assistant tool call and the tool result, linked by id
    roles = [m["role"] for m in second["body"]["messages"]]
    assert roles == ["system", "user", "assistant", "tool"]
    assistant, tool = second["body"]["messages"][2:]
    assert assistant["tool_calls"][0]["id"] == tool["tool_call_id"] == "call_abc"
    assert json.loads(tool["content"])["rows"] == [[958]]


def test_pii_attempt_is_blocked_end_to_end(fake_openrouter, db_path, tmp_path):
    fake_openrouter["script"] = [
        completion(tool_calls=[call("c1", "run_sql", json.dumps({"sql": "SELECT name, phone FROM consumers"}))]),
        completion(content="I can't share consumer names or phone numbers."),
    ]
    r = cop(db_path, tmp_path).ask("phones on DT-004?")
    assert r.queries[0]["status"] == "blocked"
    tool_msg = fake_openrouter["requests"][1]["body"]["messages"][-1]
    assert "policy_violation" in json.loads(tool_msg["content"])["error"]


def test_malformed_tool_arguments_do_not_crash(fake_openrouter, db_path, tmp_path):
    fake_openrouter["script"] = [
        completion(tool_calls=[call("c1", "run_sql", "{not valid json")]),
        completion(content="Sorry, retrying is not needed."),
    ]
    r = cop(db_path, tmp_path).ask("anything")
    tool_msg = fake_openrouter["requests"][1]["body"]["messages"][-1]
    assert "bad_tool_arguments" in json.loads(tool_msg["content"])["error"]
    assert r.status == "ok"


def test_provider_error_becomes_a_helpful_llmerror(fake_openrouter, db_path, tmp_path):
    fake_openrouter["status"] = 404
    with pytest.raises(LLMError) as e:
        cop(db_path, tmp_path).ask("hello")
    msg = str(e.value)
    assert "vendor/model-x" in msg and "OPENROUTER_API_KEY" in msg and "tool calling" in msg


# ---- Gemini (Google AI Studio, OpenAI-compatible endpoint) --------------------------------
def _use_gemini(monkeypatch):
    base = config.OPENROUTER_BASE_URL.rsplit("/api/v1", 1)[0]          # same fake server, Gemini-style path
    monkeypatch.setattr(config, "PROVIDER", "gemini")
    monkeypatch.setattr(config, "GEMINI_BASE_URL", base + "/v1beta/openai/")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-test-key")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)


def test_gemini_provider_uses_its_own_endpoint_and_key(fake_openrouter, db_path, tmp_path, monkeypatch):
    _use_gemini(monkeypatch)
    fake_openrouter["script"] = [completion(content="958 meters.")]
    r = Copilot(model="gemini-3.5-flash", db_path=db_path, audit=AuditLog(tmp_path / "a.jsonl")).ask("How many meters?")
    req = fake_openrouter["requests"][0]
    assert r.answer == "958 meters."
    assert req["path"] == "/v1beta/openai/chat/completions"
    assert req["headers"]["authorization"] == "Bearer gem-test-key"
    assert "x-title" not in req["headers"]                              # OpenRouter-only attribution header
    assert req["body"]["model"] == "gemini-3.5-flash"


def test_missing_gemini_key_names_the_right_variable(db_path, tmp_path, monkeypatch):
    from copilot.agent import MissingApiKey
    monkeypatch.setattr(config, "PROVIDER", "gemini")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(MissingApiKey) as e:
        Copilot(db_path=db_path, audit=AuditLog(tmp_path / "a.jsonl")).ask("hi")
    assert "GEMINI_API_KEY" in str(e.value) and "gemini" in str(e.value)


def test_provider_extras_like_thought_signatures_are_echoed_back(fake_openrouter, db_path, tmp_path):
    sig = {"google": {"thought_signature": "sig-123"}}
    tc = call("call_1", "run_sql", json.dumps({"sql": "SELECT count(*) FROM v_dts"}))
    tc["extra_content"] = sig
    fake_openrouter["script"] = [completion(tool_calls=[tc]), completion(content="72 DTs.")]
    cop(db_path, tmp_path).ask("How many DTs?")
    echoed = fake_openrouter["requests"][1]["body"]["messages"][2]["tool_calls"][0]
    assert echoed["extra_content"] == sig


# ---- provider quirks seen in real runs ------------------------------------------------------
def test_http_200_with_error_body_is_retried_then_succeeds(fake_openrouter, db_path, tmp_path, monkeypatch):
    monkeypatch.setattr("copilot.agent.time.sleep", lambda s: None)
    bad = {"id": "x", "error": {"message": "Provider returned error", "code": 429}}   # no "choices"
    fake_openrouter["script"] = [bad, completion(content="958 meters.")]
    r = cop(db_path, tmp_path).ask("How many meters?")
    assert r.answer == "958 meters." and len(fake_openrouter["requests"]) == 2


def test_persistent_empty_choices_raise_llmerror_with_status(fake_openrouter, db_path, tmp_path, monkeypatch):
    monkeypatch.setattr("copilot.agent.time.sleep", lambda s: None)
    fake_openrouter["script"] = [{"id": "x", "error": {"message": "rate limited upstream", "code": 429}}]
    with pytest.raises(LLMError) as e:
        cop(db_path, tmp_path).ask("hello")
    assert e.value.status_code == 429 and "no choices" in str(e.value)


def test_empty_answer_from_token_exhaustion_is_flagged(fake_openrouter, db_path, tmp_path):
    out = completion(content="")
    out["choices"][0]["finish_reason"] = "length"
    fake_openrouter["script"] = [out]
    r = cop(db_path, tmp_path).ask("anything")
    assert r.status == "truncated" and "COPILOT_MAX_TOKENS" in r.answer


# ---- rate limits: per-minute 429s are waited out, daily caps are not ----------------------------
def test_per_minute_429_is_waited_out_then_succeeds(fake_openrouter, db_path, tmp_path, monkeypatch):
    sleeps = []
    monkeypatch.setattr("copilot.agent.time.sleep", lambda s: sleeps.append(s))
    limited = (429, [{"error": {"code": 429, "message": "Quota exceeded. Please retry in 12.5s."}}])
    fake_openrouter["script"] = [limited, completion(content="958 meters.")]
    r = cop(db_path, tmp_path).ask("How many meters?")
    assert r.answer == "958 meters."
    assert any(abs(s - 13.5) < 0.01 for s in sleeps), sleeps          # honoured the provider's 12.5s hint (+1s)


def test_daily_cap_429_fails_fast_without_waiting(fake_openrouter, db_path, tmp_path, monkeypatch):
    monkeypatch.setattr("copilot.agent.time.sleep", lambda s: (_ for _ in ()).throw(AssertionError("must not wait on a daily cap")))
    capped = (429, {"error": {"code": 429, "message": "Rate limit exceeded: free-models-per-day. Add credits."}})
    fake_openrouter["script"] = [capped]
    with pytest.raises(LLMError) as e:
        cop(db_path, tmp_path).ask("hello")
    assert e.value.status_code == 429 and "free-models-per-day" in str(e.value)       # provider body is surfaced


def test_server_errors_are_retried_briefly(fake_openrouter, db_path, tmp_path, monkeypatch):
    sleeps = []
    monkeypatch.setattr("copilot.agent.time.sleep", lambda s: sleeps.append(s))
    fake_openrouter["script"] = [(503, {"error": {"code": 503, "message": "overloaded"}}), completion(content="ok")]
    assert cop(db_path, tmp_path).ask("hi").answer == "ok" and sleeps == [2]


def test_retries_give_up_eventually(fake_openrouter, db_path, tmp_path, monkeypatch):
    monkeypatch.setattr("copilot.agent.time.sleep", lambda s: None)
    fake_openrouter["script"] = [(429, {"error": {"code": 429, "message": "Quota exceeded. retry in 1s"}})]
    with pytest.raises(LLMError) as e:
        cop(db_path, tmp_path).ask("hi")
    assert e.value.status_code == 429 and len(fake_openrouter["requests"]) == 6


def test_quota_errors_are_summarised_for_humans(fake_openrouter, db_path, tmp_path, monkeypatch):
    monkeypatch.setattr("copilot.agent.time.sleep", lambda s: (_ for _ in ()).throw(AssertionError("daily cap: no waiting")))
    body = [{"error": {"code": 429, "message": "You exceeded your current quota", "status": "RESOURCE_EXHAUSTED", "details": [
        {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
         "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier", "quotaValue": "20"}]},
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "80128s"}]}}]
    fake_openrouter["script"] = [(429, body)]
    with pytest.raises(LLMError) as e:
        cop(db_path, tmp_path).ask("hello")
    msg = str(e.value)
    assert "GenerateRequestsPerDayPerProjectPerModel-FreeTier" in msg and "limit 20" in msg and "22.3h" in msg
