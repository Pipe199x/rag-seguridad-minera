"""Self-check without Azure: python test_rag.py

A fake client stands in for Azure OpenAI: bag-of-words vectors for embeddings and a scripted chat reply.
"""
import hashlib
import os
from types import SimpleNamespace as NS

import numpy as np

import ingest
import rag

os.environ.setdefault("RAG_MIN_SCORE", "0.30")


class FakeClient:
    def __init__(self, reply="Está prohibido [1]. Debe reubicarse [2]. Fuente inexistente [9]."):
        self.reply, self.chat_calls = reply, 0
        self.embeddings = NS(create=self._embed)
        self.chat = NS(completions=NS(create=self._chat))

    @staticmethod
    def _vec(text, dim=512):
        v = np.zeros(dim)
        for w in ingest.norm(text).split():
            w = w.strip(".,;:¿?()\"")
            if len(w) > 3:
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % dim] += 1
        return v if v.any() else np.ones(dim)

    def _embed(self, input, model):
        return NS(data=[NS(embedding=self._vec(t).tolist()) for t in input])

    def _chat(self, model, messages, temperature, **kw):
        self.chat_calls += 1
        return NS(choices=[NS(message=NS(content=self.reply))])


DOC_1886 = """DECRETA:
ARTÍCULO 4°. Frentes abandonados. Restringir el acceso con señales preventivas.
ARTÍCULO 5°. Trabajo de menores de edad y mujeres. Queda prohibido el trabajo de mujeres en estado de embarazo en labores subterráneas.
PARÁGRAFO. El empleador debe reubicar a la trabajadora embarazada en labores de superficie.
ARTÍCULO 6°. Prohibición de ingreso de animales. Se prohíbe el ingreso de animales.
"""
DOC_944 = """Artículo 1. Modificar el artículo 6 del Decreto 1886 de 2015, el cual quedará así:
"Artículo 6°. Ingreso de animales. Solo perros de rescate pueden ingresar.
Artículo 2. Modificar el Capítulo III del Decreto 1886 de 2015, el cual quedará así:
Artículo 14. Capacitación. El empleador capacita.
Artículo 15. Personas objeto. Todos los trabajadores.
Artículo 3. Vigencia. Rige desde su publicación.
"""


def test_split_and_amendments():
    a1886 = ingest.split_articles(DOC_1886)
    assert sorted(a1886) == [4, 5, 6]
    assert "PARÁGRAFO" in a1886[5]  # parágrafos stay inside their article
    a944 = ingest.split_articles(DOC_944, sequential=True)
    assert sorted(a944) == [1, 2, 3], a944.keys()  # nested 14/15 (quote lost) are not new 944 articles
    assert ingest.amended_by(a944) == {6: 1, 14: 2, 15: 2}
    chunks, _ = ingest.build_chunks(a1886, a944)
    refs = {c["ref"] for c in chunks}
    assert "Art. 6, Dec. 1886/2015" not in refs  # superseded text is not indexed
    assert "Art. 6, Dec. 1886/2015 (modificado por Art. 1, Dec. 944/2022)" in refs
    assert "Arts. 14-15, Dec. 1886/2015 (modificados por Art. 2, Dec. 944/2022)" in refs
    assert ingest.title_of(a1886[4]) == "Frentes abandonados"
    assert ingest.title_of('"Artículo 2°. Ámbito de aplicación, Las siguientes personas') == "Ámbito de aplicación"


def test_long_article_is_split():
    body = "ARTÍCULO 7°. Definiciones. X.\n" + "\n".join("Término: " + "palabra " * 60 for _ in range(20))
    parts = ingest.pieces(body)
    assert len(parts) > 1 and all(len(p) <= ingest.MAX_CHARS + 600 for p in parts)
    assert " ".join(parts).split() == body.split()  # no words lost or duplicated


def index(client):
    chunks, _ = ingest.build_chunks(ingest.split_articles(DOC_1886), {})
    return chunks, rag.embed([rag.chunk_text(c) for c in chunks], client, "fake")


def test_answer_cites_and_drops_fake_citations():
    client = FakeClient()
    chunks, m = index(client)
    out = rag.answer("¿Puede una trabajadora embarazada laborar en labores subterráneas?", client, chunks, m)
    assert out["answered"] and client.chat_calls == 1
    assert out["sources"][0]["ref"] == "Art. 5, Dec. 1886/2015", out["sources"]
    assert "[Art. 5, Dec. 1886/2015]" in out["answer"]
    assert "[9]" not in out["answer"]  # citation to a non-existent source is removed
    assert out["cited"][0] == "Art. 5, Dec. 1886/2015"


def test_refuses_when_model_says_not_covered():
    client = FakeClient(reply=rag.NOT_COVERED)
    chunks, m = index(client)
    out = rag.answer("¿Puede una trabajadora embarazada laborar?", client, chunks, m)
    assert not out["answered"] and out["answer"] == rag.REFUSAL and out["cited"] == []


def test_refuses_without_calling_model_when_nothing_relevant():
    client = FakeClient()
    chunks, m = index(client)
    out = rag.answer("¿Cuál es el salario mínimo en 2027?", client, chunks, m)
    assert not out["answered"] and client.chat_calls == 0 and out["sources"] == []


def test_eval_ref_parsing():
    import eval as ev
    assert ev.articles("Art. 5, Dec. 1886/2015") == {5}
    assert ev.articles("Art. 2, Dec. 1886/2015 (modificado por Art. 1, Dec. 944/2022)") == {2}
    assert ev.articles("Arts. 14-19, Dec. 1886/2015 (modificados por Art. 4, Dec. 944/2022)") == set(range(14, 20))
    assert ev.articles("Art. 27, Dec. 944/2022") == set()


def test_api_validation_and_health():
    from fastapi.testclient import TestClient
    import app
    api = TestClient(app.app)
    assert api.get("/health").status_code == 200
    assert api.post("/ask", json={"question": "x"}).status_code == 422  # too short
    assert api.post("/ask", json={"question": "a" * 501}).status_code == 422  # too long
    client = FakeClient()
    app.resources.cache_clear()
    app.resources = lambda: (client, *index(client))
    r = api.post("/ask", json={"question": "¿Puede una trabajadora embarazada laborar en labores subterráneas?"})
    assert r.status_code == 200 and r.json()["answered"], r.text
    assert api.get("/").status_code == 200
    assert api.get("/static/mineros-logo.svg").status_code == 200
    assert "·" not in api.get("/").text  # no middle dots in the page


def test_rate_limits():
    import app
    from fastapi import HTTPException
    app._recent.clear()
    for _ in range(app.PER_MINUTE):
        app.check_limits("1.2.3.4")
    try:
        app.check_limits("1.2.3.4")
        raise AssertionError("per-minute limit not enforced")
    except HTTPException as e:
        assert e.status_code == 429
    app.check_limits("5.6.7.8")  # other visitors are unaffected
    app._daily["count"] = app.DAILY_LIMIT
    try:
        app.check_limits("9.9.9.9")
        raise AssertionError("daily limit not enforced")
    except HTTPException as e:
        assert e.status_code == 429
    app._daily["count"] = 0
    req = type("R", (), {"headers": {"x-forwarded-for": "181.1.2.3:51234, 10.0.0.1"}, "client": None})()
    assert app.client_ip(req) == "181.1.2.3"


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"OK: {len(tests)} tests passed")
