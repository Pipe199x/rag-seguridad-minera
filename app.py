"""FastAPI service: POST /ask, GET /health, and the demo page at /.

Run: uvicorn app:app  ->  http://localhost:8000  (API docs at /docs)
"""
import logging
import os
import time
from collections import defaultdict, deque
from datetime import date
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import rag

log = logging.getLogger("rag")
app = FastAPI(title="RAG Seguridad Minera",
              description="Preguntas sobre el Decreto 1886 de 2015 y el Decreto 944 de 2022, con citas.")


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500, examples=["¿Se puede reabrir un frente abandonado?"])


class Source(BaseModel):
    ref: str
    score: float
    snippet: str


class Answer(BaseModel):
    answered: bool
    answer: str
    sources: list[Source]
    cited: list[str]


# Public-demo protection: every question costs money, so cap usage.
# ponytail: in-memory counters, per process; fine for one free-tier instance, use Redis if scaled out.
PER_MINUTE = int(os.getenv("RATE_PER_MINUTE", "5"))
DAILY_LIMIT = int(os.getenv("DAILY_LIMIT", "200"))
_recent = defaultdict(deque)
_daily = {"day": date.today(), "count": 0}


def client_ip(request: Request):
    fwd = request.headers.get("x-forwarded-for", "")  # App Service proxy: "ip:port, ..."
    ip = fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "?")
    return ip.rsplit(":", 1)[0] if ip.count(":") == 1 else ip


def check_limits(ip):
    now = time.monotonic()
    q = _recent[ip]
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= PER_MINUTE:
        raise HTTPException(429, "Demasiadas preguntas seguidas. Espere un minuto.")
    if _daily["day"] != date.today():
        _daily.update(day=date.today(), count=0)
    if _daily["count"] >= DAILY_LIMIT:
        raise HTTPException(429, "La demo alcanzó su límite diario de preguntas. Vuelva mañana.")
    q.append(now)
    _daily["count"] += 1


@lru_cache
def resources():
    return rag.get_client(), *rag.load()


@app.get("/health")
def health():
    return {"status": "ok", "index": (rag.DATA / "index.npy").exists()}


@app.post("/ask", response_model=Answer)
def ask(q: Question, request: Request):
    check_limits(client_ip(request))
    try:
        client, chunks, matrix = resources()
    except FileNotFoundError:
        raise HTTPException(503, "Índice no construido: ejecute `python ingest.py`.")
    except RuntimeError as e:  # missing Azure settings; message names the variables, never values
        raise HTTPException(503, str(e))
    try:
        return rag.answer(q.question.strip(), client, chunks, matrix)
    except Exception:
        log.exception("ask failed")
        raise HTTPException(502, "El servicio de IA no respondió. Intente de nuevo.")


app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(Path(__file__).parent / "static" / "index.html")
