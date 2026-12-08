import json

import pytest
from fastapi.testclient import TestClient

from copilot import api, config
from copilot.agent import TOOLS, Copilot, LLMError, MissingApiKey
from copilot.audit import AuditLog
from tests.conftest import StubClient, reply, text, tool


@pytest.fixture
def audit(tmp_path):
    return AuditLog(tmp_path / "audit.jsonl")


def make(script, db_path, audit):
    stub = StubClient(script)
    return Copilot(client=stub, db_path=db_path, audit=audit), stub


def test_happy_path_runs_sql_then_answers(db_path, audit):
    cop, stub = make([
        reply(tool("run_sql", sql="SELECT count(*) AS n FROM v_meters", purpose="count meters")),
        reply(text("There are 958 meters."), stop="end_turn", tin=150, tout=30),
    ], db_path, audit)
    r = cop.ask("How many meters?", user="tester")
    assert r.answer == "There are 958 meters." and r.status == "ok" and r.steps == 2
    assert r.queries[0]["status"] == "ok" and r.queries[0]["rows"] == [[958]]
    assert r.usage == {"input_tokens": 250, "output_tokens": 50}
    # the model was given the tools, the rules and the date
    first = stub.calls[0]
    assert {t["function"]["name"] for t in first["tools"]} == {"run_sql", "describe_view"}
    sys_msg = first["messages"][0]
    assert sys_msg["role"] == "system" and "SYNTHETIC" in sys_msg["content"] and config.DATA_AS_OF in sys_msg["content"]
    # tool result was fed back as a role=tool message tied to the call id
    fed = stub.calls[1]["messages"][-1]
    assert fed["role"] == "tool" and fed["tool_call_id"].startswith("call_") and '"row_count": 1' in fed["content"]
    assert "error" not in json.loads(fed["content"])


def test_pii_request_is_blocked_and_audited(db_path, audit):
    cop, stub = make([
        reply(tool("run_sql", sql="SELECT name, phone FROM consumers")),
        reply(text("I can't share consumer names or phone numbers."), stop="end_turn"),
    ], db_path, audit)
    r = cop.ask("phone numbers of consumers on DT-004", user="tester")
    assert r.queries[0]["status"] == "blocked" and r.queries[0]["code"] == "relation_not_allowed"
    fed = stub.calls[1]["messages"][-1]
    assert fed["role"] == "tool" and "policy_violation" in json.loads(fed["content"])["error"]
    # audit has the blocked SQL and counts, but no rows and no answer text
    entry = json.loads(audit.path.read_text().splitlines()[-1])
    assert entry["audit_id"] == r.audit_id and entry["user"] == "tester"
    assert entry["queries"][0]["status"] == "blocked"
    raw = audit.path.read_text()
    assert "rows" not in entry["queries"][0] and "can't share" not in raw


def test_sql_error_lets_model_retry(db_path, audit):
    cop, _ = make([
        reply(tool("run_sql", sql="SELECT nope FROM v_meters")),
        reply(tool("run_sql", sql="SELECT count(*) FROM v_meters")),
        reply(text("958"), stop="end_turn"),
    ], db_path, audit)
    r = cop.ask("count", user="t")
    assert [q["status"] for q in r.queries] == ["sql_error", "ok"] and r.answer == "958"


def test_describe_view_goes_through_the_guard(db_path, audit):
    cop, stub = make([
        reply(tool("describe_view", view="v_dts")),
        reply(tool("describe_view", view="consumers")),
        reply(text("done"), stop="end_turn"),
    ], db_path, audit)
    r = cop.ask("what is in v_dts", user="t")
    assert r.queries[0]["status"] == "ok" and r.queries[0]["columns"][0] == "dt_id"
    assert r.queries[1]["status"] == "blocked"


def test_step_limit_is_reported(db_path, audit):
    cop, _ = make([reply(tool("run_sql", sql="SELECT 1"))], db_path, audit)  # model never stops
    r = cop.ask("loop forever", user="t")
    assert r.status == "step_limit" and r.steps == config.MAX_TOOL_STEPS
    assert json.loads(audit.path.read_text().splitlines()[-1])["status"] == "step_limit"


def test_rows_to_model_are_capped(db_path, audit):
    cop, stub = make([
        reply(tool("run_sql", sql="SELECT meter_id FROM v_meters")),
        reply(text("ok"), stop="end_turn"),
    ], db_path, audit)
    cop.ask("list all meters", user="t")
    payload = json.loads(stub.calls[1]["messages"][-1]["content"])
    assert payload["shown"] == config.ROWS_TO_MODEL and payload["truncated"]


def test_missing_api_key_message(monkeypatch, db_path, audit):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(MissingApiKey):
        Copilot(db_path=db_path, audit=audit).ask("hi")


# ---- HTTP layer --------------------------------------------------------------
def test_api_health_and_ask(db_path, audit, monkeypatch):
    cop, _ = make([
        reply(tool("run_sql", sql="SELECT count(*) FROM v_dts", purpose="count DTs")),
        reply(text("72 DTs."), stop="end_turn"),
    ], db_path, audit)
    monkeypatch.setattr(api, "_copilot", cop)
    c = TestClient(api.app)
    assert c.get("/health").json()["status"] == "ok"
    r = c.post("/ask", json={"question": "How many DTs?"}, headers={"X-User": "alice"})
    body = r.json()
    assert r.status_code == 200 and body["answer"] == "72 DTs." and body["audit_id"]
    assert "rows" not in body["queries"][0] and body["queries"][0]["sql"].startswith("SELECT")
    assert json.loads(audit.path.read_text().splitlines()[-1])["user"] == "alice"


def test_api_without_key_returns_503(db_path, audit, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(api, "_copilot", Copilot(db_path=db_path, audit=audit))
    assert TestClient(api.app).post("/ask", json={"question": "hello there"}).status_code == 503


def test_system_prompt_warns_about_the_timestamp_boundary():
    from copilot import semantic
    p = semantic.system_prompt()
    assert "CAST(ts AS DATE) BETWEEN" in p and "ts <= DATE" in p
