"""HTTP API:  uvicorn copilot.api:app --reload"""
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from . import config, db
from .agent import Copilot, LLMError, MissingApiKey

app = FastAPI(title="Smart Meter Data Copilot", version="0.1.0",
              description="Natural-language questions over synthetic AMI/MDMS data, with a read-only SQL guard and audit trail.")
_copilot: Copilot | None = None


def get_copilot() -> Copilot:
    global _copilot
    if _copilot is None:
        _copilot = Copilot()
    return _copilot


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


class AskResponse(BaseModel):
    answer: str
    audit_id: str
    status: str
    model: str
    latency_s: float
    usage: dict
    queries: list[dict]


@app.get("/health")
def health():
    return {"status": "ok", "model": config.MODEL, "data_as_of": config.DATA_AS_OF,
            "db_ready": config.DB_PATH.exists(), "views": sorted(db.ALLOWED_VIEWS)}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, x_user: str = Header(default="anonymous")):
    try:
        r = get_copilot().ask(req.question, user=x_user)
    except MissingApiKey as e:
        raise HTTPException(status_code=503, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except LLMError as e:
        raise HTTPException(status_code=502, detail=str(e))
    return AskResponse(
        answer=r.answer, audit_id=r.audit_id, status=r.status, model=r.model,
        latency_s=round(r.latency_s, 2), usage=r.usage,
        # expose SQL and row counts for transparency, never raw rows
        queries=[{k: q.get(k) for k in ("sql", "status", "code", "row_count", "purpose")} for q in r.queries])
