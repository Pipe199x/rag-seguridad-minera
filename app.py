"""FastAPI service: POST /ask, GET /health, and the demo page at /.

Run: uvicorn app:app  ->  http://localhost:8000  (API docs at /docs)
"""
import logging
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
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


@lru_cache
def resources():
    return rag.get_client(), *rag.load()


@app.get("/health")
def health():
    return {"status": "ok", "index": (rag.DATA / "index.npy").exists()}


@app.post("/ask", response_model=Answer)
def ask(q: Question):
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


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(Path(__file__).parent / "static" / "index.html")
