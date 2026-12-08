import os

# Hermetic tests: never read the developer's .env or inherit their provider, model or keys.
os.environ["COPILOT_NO_DOTENV"] = "1"
for _k in ("COPILOT_PROVIDER", "COPILOT_MODEL", "OPENROUTER_API_KEY", "GEMINI_API_KEY", "OPENROUTER_BASE_URL", "GEMINI_BASE_URL"):
    os.environ.pop(_k, None)

import json
from types import SimpleNamespace

import pytest

from copilot import synthetic


@pytest.fixture(scope="session")
def db_path(tmp_path_factory):
    p = tmp_path_factory.mktemp("data") / "test.duckdb"
    synthetic.generate(p, verbose=False)
    return p


# ---- scripted stand-in for the OpenRouter client (OpenAI chat-completions shape; no network, no key) ----
def text(t):
    return SimpleNamespace(type="text", text=t)


def tool(name, **inp):
    tool.n = getattr(tool, "n", 0) + 1
    return SimpleNamespace(type="tool_use", id=f"call_{tool.n}", name=name, input=inp)


def reply(*blocks, stop=None, tin=100, tout=20):
    calls = [SimpleNamespace(id=b.id, type="function",
                             function=SimpleNamespace(name=b.name, arguments=json.dumps(b.input)))
             for b in blocks if b.type == "tool_use"]
    content = "".join(b.text for b in blocks if b.type == "text") or None
    msg = SimpleNamespace(content=content, tool_calls=calls or None)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="tool_calls" if calls else "stop")],
                           usage=SimpleNamespace(prompt_tokens=tin, completion_tokens=tout))


class StubClient:
    def __init__(self, script):
        self.script, self.calls = list(script), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(json.loads(json.dumps(kw, default=lambda o: getattr(o, "__dict__", str(o)))))
        return self.script.pop(0) if len(self.script) > 1 else self.script[0]
