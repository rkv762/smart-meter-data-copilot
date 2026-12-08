import json

import pytest

from copilot import config
from copilot.agent import AgentResult, LLMError
from evals import runner


class FakeCopilot:
    model = "fake/model"
    script = {}

    def ask(self, question, user="cli"):
        out = self.script[question]
        if isinstance(out, BaseException):
            raise out
        return AgentResult(answer=out, usage={"input_tokens": 100, "output_tokens": 10}, latency_s=0.1)


@pytest.fixture
def setup(monkeypatch, db_path, tmp_path):
    monkeypatch.setattr(config, "DB_PATH", db_path)
    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr("copilot.agent.Copilot", FakeCopilot)
    qs = {q["id"]: q["question"] for q in runner.load_questions()}
    return qs, tmp_path / "results"


def saved(results_dir):
    (f,) = list(results_dir.glob("eval_*.json"))
    return json.loads(f.read_text())


def test_credit_error_keeps_completed_work_and_says_how_to_resume(setup, capsys):
    qs, out = setup
    FakeCopilot.script = {
        qs["Q01"]: "There are 958 meters.",
        qs["Q02"]: LLMError("transient", 500),                 # non-fatal: recorded, run continues
        qs["Q03"]: LLMError("out of credits", 402),            # fatal: stop cleanly
        qs["Q04"]: "never asked",
    }
    rc = runner.run_eval(limit=4)
    data = saved(out)
    assert rc == 1
    assert [r["id"] for r in data["results"]] == ["Q01"] and data["results"][0]["pass"]
    assert [e["id"] for e in data["errors"]] == ["Q02", "Q03"]
    assert data["summary"]["not_run"] == ["Q04"] and "402" in data["summary"]["aborted"]
    assert "--only Q02,Q03,Q04" in capsys.readouterr().out


def test_only_runs_just_the_requested_questions(setup):
    qs, out = setup
    FakeCopilot.script = {qs["Q01"]: "958 meters", qs["Q11"]: "There are 29 industrial consumers."}
    rc = runner.run_eval(only=["Q11", "Q01"])
    data = saved(out)
    assert rc == 0 and sorted(r["id"] for r in data["results"]) == ["Q01", "Q11"]
    assert data["summary"]["accuracy_on_answered"] == 1.0


def test_unexpected_exception_does_not_lose_the_run(setup):
    qs, out = setup
    FakeCopilot.script = {qs["Q01"]: "958 meters", qs["Q02"]: ValueError("weird provider payload"), qs["Q03"]: "DT-032 DT-043 DT-002 DT-034"}
    rc = runner.run_eval(limit=3)
    data = saved(out)
    assert rc == 1 and [r["id"] for r in data["results"]] == ["Q01", "Q03"]
    assert data["errors"][0]["id"] == "Q02" and "ValueError" in data["errors"][0]["error"]


def test_ctrl_c_saves_partial_results(setup):
    qs, out = setup
    FakeCopilot.script = {qs["Q01"]: "958 meters", qs["Q02"]: KeyboardInterrupt()}
    runner.run_eval(limit=3)
    data = saved(out)
    assert [r["id"] for r in data["results"]] == ["Q01"] and "interrupted" in data["summary"]["aborted"]


def test_unicode_hyphens_in_ids_still_match():
    q = {"type": "id_set"}
    s = runner.score(q, "Top DTs: DT‑006, DT–013, DT‐070 and DT—012", ["DT-006", "DT-013", "DT-070", "DT-012"])
    assert s["pass"], s
