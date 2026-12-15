"""Retrieval-augmented answers over the mining-safety decrees, with article citations.

Settings come from the environment (or a local .env that is never committed):
  AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, AZURE_OPENAI_API_VERSION,
  AZURE_OPENAI_CHAT_DEPLOYMENT, AZURE_OPENAI_EMBED_DEPLOYMENT
Optional: RAG_TOP_K (default 5), RAG_MIN_SCORE (default 0.30).
"""
import json
import os
import re
from pathlib import Path

import numpy as np

DATA = Path("data")
NOT_COVERED = "NO_CUBIERTO"
REFUSAL = ("No encontré esta información en el Decreto 1886 de 2015 ni en el Decreto 944 de 2022. "
           "Reformule la pregunta o consulte la norma completa.")
SYSTEM = (
    "Eres un asistente de seguridad minera para Colombia. Responde en español, de forma breve y precisa, "
    "usando SOLO las fuentes numeradas que recibes. Después de cada afirmación cita la fuente así: [1]. "
    "Si una fuente indica que un artículo fue modificado por el Decreto 944 de 2022, esa es la versión vigente. "
    f"Si las fuentes no responden la pregunta, responde exactamente {NOT_COVERED} y nada más."
)


def settings():
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    return {
        "top_k": int(os.getenv("RAG_TOP_K", "5")),
        "min_score": float(os.getenv("RAG_MIN_SCORE", "0.30")),
        "chat": os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-4.1-mini"),
        "embed": os.getenv("AZURE_OPENAI_EMBED_DEPLOYMENT", "text-embedding-3-small"),
    }


def get_client():
    from openai import AzureOpenAI
    settings()  # loads .env
    missing = [v for v in ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY") if not os.getenv(v)]
    if missing:
        raise RuntimeError(f"Faltan variables de entorno: {', '.join(missing)} (ver .env.example)")
    # Accept both the resource URL and the newer ".../openai/v1" form copied from the portal.
    endpoint = re.sub(r"/openai(/v1)?/?$", "", os.environ["AZURE_OPENAI_ENDPOINT"].strip())
    return AzureOpenAI(azure_endpoint=endpoint,
                       api_key=os.environ["AZURE_OPENAI_API_KEY"],
                       api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"))


def embed(texts, client, model, batch=64):
    """Unit-normalised embeddings, so a dot product is cosine similarity."""
    vecs = []
    for i in range(0, len(texts), batch):
        resp = client.embeddings.create(input=texts[i:i + batch], model=model)
        vecs += [d.embedding for d in resp.data]
    m = np.array(vecs, dtype=np.float32)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


PREAMBLE = re.compile(r"(?is)^art[íi]culo\s+\d+\s*[°ºo]?\s*\.\s*modificar\b.{0,200}?quedar[áa]\s+as[íi]\s*:?\s*")


def chunk_text(c):
    """Text that gets embedded: reference, title and body, without the amendment boilerplate
    ("Artículo N. Modificar el artículo X ... el cual quedará así:") shared by every 944 piece."""
    return f"{c['ref']}. {c['title']}\n{PREAMBLE.sub('', c['text'])}"


def build_index(chunks, client=None):
    client = client or get_client()
    m = embed([chunk_text(c) for c in chunks], client, settings()["embed"])
    np.save(DATA / "index.npy", m)
    return m


def load():
    chunks = json.loads((DATA / "chunks.json").read_text(encoding="utf-8"))
    return chunks, np.load(DATA / "index.npy")


def retrieve(question, client, chunks, matrix, k, model):
    q = embed([question], client, model)[0]
    scores = matrix @ q
    top = np.argsort(-scores)[:k]
    return [(chunks[i], float(scores[i])) for i in top]


def snippet(text, n=220):
    body = re.sub(r"\s+", " ", text)
    return body if len(body) <= n else body[:n].rsplit(" ", 1)[0] + "…"


def answer(question, client=None, chunks=None, matrix=None):
    """Return {answered, answer, sources:[{ref, score, snippet}], cited:[ref]}."""
    s = settings()
    client = client or get_client()
    if chunks is None or matrix is None:
        chunks, matrix = load()
    hits = retrieve(question, client, chunks, matrix, s["top_k"], s["embed"])
    sources = [{"ref": c["ref"], "score": round(sc, 3), "snippet": snippet(c["text"])} for c, sc in hits]
    relevant = [(c, sc) for c, sc in hits if sc >= s["min_score"]]
    if not relevant:  # nothing close enough: refuse without calling the model
        return {"answered": False, "answer": REFUSAL, "sources": [], "cited": []}
    context = "\n\n".join(f"[{i}] {c['ref']}\n{c['text']}" for i, (c, _) in enumerate(relevant, 1))
    resp = client.chat.completions.create(
        model=s["chat"], temperature=0, max_tokens=500,
        messages=[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": f"Fuentes:\n{context}\n\nPregunta: {question}"}])
    text = (resp.choices[0].message.content or "").strip()
    if not text or NOT_COVERED in text:
        return {"answered": False, "answer": REFUSAL, "sources": sources[:len(relevant)], "cited": []}
    cited = []
    def to_ref(m):
        i = int(m.group(1))
        if 1 <= i <= len(relevant):
            ref = relevant[i - 1][0]["ref"]
            if ref not in cited:
                cited.append(ref)
            return f"[{ref}]"
        return ""  # drop citations to sources that do not exist
    text = re.sub(r"\[(\d+)\]", to_ref, text)
    return {"answered": True, "answer": text, "sources": sources[:len(relevant)], "cited": cited}
