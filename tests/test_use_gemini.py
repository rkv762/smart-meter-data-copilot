import importlib.util
import stat
from pathlib import Path

spec = importlib.util.spec_from_file_location("use_gemini", Path(__file__).resolve().parent.parent / "scripts" / "use_gemini.py")
ug = importlib.util.module_from_spec(spec); spec.loader.exec_module(ug)

START = ("OPENROUTER_API_KEY=or-secret\nCOPILOT_MODEL=anthropic/claude-sonnet-5\nCOPILOT_MAX_STEPS=8\n\n"
         "# comment\n# COPILOT_PROVIDER=gemini\n# GEMINI_API_KEY=\n")


def test_enable_gemini_keeps_other_lines(tmp_path):
    f = tmp_path / ".env"; f.write_text(START)
    assert ug.main(f, key="gem-key-123") == 0
    t = f.read_text()
    assert "COPILOT_PROVIDER=gemini\n" in t and "GEMINI_API_KEY=gem-key-123\n" in t and "COPILOT_MODEL=gemini-3.5-flash\n" in t
    assert "OPENROUTER_API_KEY=or-secret" in t and "COPILOT_MAX_STEPS=8" in t
    assert "# COPILOT_PROVIDER" not in t and t.count("COPILOT_MODEL=") == 1
    assert stat.S_IMODE(f.stat().st_mode) == 0o600


def test_back_to_openrouter_comments_out_provider(tmp_path):
    f = tmp_path / ".env"; f.write_text(START); ug.main(f, key="gem-key-123")
    assert ug.main(f, back=True) == 0
    t = f.read_text()
    assert "# COPILOT_PROVIDER=gemini" in t and "COPILOT_MODEL=anthropic/claude-sonnet-5" in t and "or-secret" in t


def test_bad_key_changes_nothing(tmp_path):
    f = tmp_path / ".env"; f.write_text(START)
    assert ug.main(f, key="has spaces") == 2 and f.read_text() == START


def test_works_on_a_missing_or_minimal_file(tmp_path):
    f = tmp_path / ".env"
    assert ug.main(f, key="k1") == 0
    assert f.read_text().count("GEMINI_API_KEY=k1") == 1


def test_reuses_a_key_that_is_already_in_the_file_even_if_commented(tmp_path):
    f = tmp_path / ".env"
    f.write_text("OPENROUTER_API_KEY=or-secret\nCOPILOT_MODEL=anthropic/claude-sonnet-5\n# COPILOT_PROVIDER=gemini\n# GEMINI_API_KEY=AIzaPastedEarlier\n")
    assert ug.main(f) == 0                                   # no key argument, no prompt
    t = f.read_text()
    assert "GEMINI_API_KEY=AIzaPastedEarlier\n" in t and "# GEMINI_API_KEY" not in t
    assert "COPILOT_PROVIDER=gemini\n" in t and "COPILOT_MODEL=gemini-3.5-flash\n" in t and "or-secret" in t
