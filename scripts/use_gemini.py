"""Switch this project to Gemini (Google AI Studio free key) by editing .env safely.

    .venv/bin/python scripts/use_gemini.py          # asks for the key with hidden input
    .venv/bin/python scripts/use_gemini.py --back   # switch back to OpenRouter

Only .env is touched; other lines (e.g. OPENROUTER_API_KEY) are kept. The key is never printed.
"""
import argparse
import getpass
import os
import re
import stat
import sys
from pathlib import Path

ENV = Path(__file__).resolve().parent.parent / ".env"


def set_var(text: str, name: str, value: str | None) -> str:
    """Set NAME=value (uncommenting a '# NAME=' line if present). value=None comments the variable out."""
    active = re.compile(rf"^{name}=.*$", re.M)
    commented = re.compile(rf"^#\s*{name}=.*$", re.M)
    if value is None:
        return active.sub(lambda m: "# " + m.group(0), text)
    line = f"{name}={value}"
    if active.search(text):
        return active.sub(lambda m: line, text, count=1)
    if commented.search(text):
        return commented.sub(lambda m: line, text, count=1)
    return text.rstrip("\n") + f"\n{line}\n"


def main(env: Path = ENV, key: str | None = None, back: bool = False) -> int:
    text = env.read_text() if env.exists() else ""
    if back:
        text = set_var(text, "COPILOT_PROVIDER", None)
        text = set_var(text, "COPILOT_MODEL", "anthropic/claude-sonnet-5")
        msg = "Switched back to OpenRouter (default model anthropic/claude-sonnet-5)."
    else:
        existing = re.search(r"^#?\s*GEMINI_API_KEY=(\S+)\s*$", text, re.M)      # key already pasted, maybe still commented out
        key = key or (existing.group(1) if existing else getpass.getpass("Paste your Gemini API key (hidden): ").strip())
        if not key or re.search(r"\s", key):
            print("No key entered, or it contains spaces. Nothing changed.", file=sys.stderr)
            return 2
        text = set_var(text, "COPILOT_PROVIDER", "gemini")
        text = set_var(text, "GEMINI_API_KEY", key)
        text = set_var(text, "COPILOT_MODEL", "gemini-3.5-flash")
        msg = f"Gemini enabled in {env.name}: provider=gemini, model=gemini-3.5-flash, key saved ({len(key)} chars, not shown)."
    env.write_text(text)
    os.chmod(env, stat.S_IRUSR | stat.S_IWUSR)
    print(msg)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--back", action="store_true")
    raise SystemExit(main(back=ap.parse_args().back))
