"""Local UI check without Azure: python demo_fake.py -> http://localhost:8001

Serves the real page and API, but with the test suite's fake client over the real decree chunks
(word-overlap search, scripted reply). For checking the page only; answers are not real.
"""
import json
import os

import uvicorn

os.environ["RAG_MIN_SCORE"] = "0.05"  # fake word-overlap scores are lower than real embeddings

import app
import rag
from test_rag import FakeClient

client = FakeClient(reply="Respuesta simulada para revisar la interfaz [1]. Segunda frase [2].")
chunks = json.loads((rag.DATA / "chunks.json").read_text(encoding="utf-8"))
matrix = rag.embed([rag.chunk_text(c) for c in chunks], client, "fake")
app.resources = lambda: (client, chunks, matrix)

if __name__ == "__main__":
    uvicorn.run(app.app, host="127.0.0.1", port=8001)
