"""Append-only audit trail (JSON Lines).

Records who asked what, which SQL ran or was blocked, and how many rows came back.
It deliberately never stores result rows or the model's answer text, so the log
itself holds no consumer-level data (data minimisation, DPDPA 2023).
"""
import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from . import config

_lock = threading.Lock()


class AuditLog:
    def __init__(self, path: Path | None = None):
        self.path = Path(path or config.AUDIT_PATH)

    def record(self, *, user: str, question: str, queries: list[dict], model: str,
               usage: dict, status: str, latency_s: float) -> str:
        audit_id = uuid.uuid4().hex[:12]
        entry = {
            "audit_id": audit_id,
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "user": user,
            "question": question,
            "model": model,
            "status": status,
            "latency_s": round(latency_s, 2),
            "usage": usage,
            "queries": [{k: q.get(k) for k in ("sql", "status", "code", "row_count", "ms", "purpose")}
                        for q in queries],
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _lock, self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        return audit_id
