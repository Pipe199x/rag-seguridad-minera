"""Ingest: PDF text -> clean articles -> chunks (+ embeddings when Azure is configured).

Sources (public, Colombian Government):
  data/raw/dec1886_funcionpublica.pdf  official consolidated text of Decreto 1886/2015
  data/raw/dec1886_anm_scan.pdf        scanned copy (ANM), OCR text layer
  data/raw/dec944_2022_anm.pdf         scanned copy (ANM), OCR text layer; amends 1886

Usage: python ingest.py            # writes data/chunks.json, data/ocr_report.json, data/index.npy
       python ingest.py --no-embed # skip the Azure call (chunks + OCR report only)
"""
import argparse
import difflib
import json
import re
import unicodedata
from pathlib import Path

import pymupdf

RAW = Path("data/raw")
OUT = Path("data")
SOURCES = {
    "dec1886_funcionpublica.pdf": "https://www.funcionpublica.gov.co/eva/gestornormativo/norma_pdf.php?i=65325",
    "dec1886_anm_scan.pdf": "https://www.anm.gov.co/sites/default/files/decreto_1886_de_2015.pdf",
    "dec944_2022_anm.pdf": "https://www.anm.gov.co/sites/default/files/DECRETO_944_DEL_1_DE_JUNIO_DE_2022.pdf",
}


def ensure_raw():
    """Download the public PDFs once; refuse anything that is not a PDF."""
    import urllib.request
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        path = RAW / name
        if path.exists():
            continue
        with urllib.request.urlopen(url, timeout=120) as r:
            data = r.read()
        if b"%PDF" not in data[:1024]:
            raise RuntimeError(f"{url} did not return a PDF")
        path.write_bytes(data)
        print(f"downloaded {name} ({len(data):,} bytes)")
MAX_CHARS = 2500  # long articles (e.g. Art. 7 definitions) are split on paragraph boundaries

# Page furniture to drop: Función Pública headers/footers and ANM scan headers.
NOISE = re.compile(
    r"^(Departamento Administrativo de la Función Pública|Decreto 1886 de 2015|EVA - Gestor Normativo"
    r"|\d{1,3}|DECRETO\s*N.{0,3}|\d{3,4}|DE|Hoja\.?\s*N.{0,3}\s*\d+\s*de\s*\d+"
    r"|Continuación del Decreto:.*)\s*$",
    re.IGNORECASE,
)
# Top-level article heading at the start of a line. Quoted ("Artículo 2°...) replacement text inside
# Decreto 944 starts with a quote, so the ^ anchor skips it.
ARTICLE = re.compile(r"(?im)^\s*art[íi]culo\s+(\d+)\s*[°ºo]?\s*\.")
# Article headings inside replacement text; OCR sometimes turns the opening quote into junk (e.g. "U").
NESTED = re.compile(r"(?im)^\W{0,2}\w?\W{0,2}art[íi]culo\s+(\d+)\s*[°ºo]?\s*\.")
AMENDS = re.compile(r"(?i)^art[íi]culo\s+\d+\s*[°ºo]?\s*\.\s*modificar\b")
MODIFIES = re.compile(r"(?i)modificar\s+el\s+art[íi]culo\s+(\d+)\s+del\s+decreto\s+1886")


def pdf_text(path):
    text = "\n".join(page.get_text() for page in pymupdf.open(path))
    text = unicodedata.normalize("NFKC", text)  # ligatures (ﬁ) and decomposed accents
    lines = [ln.strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln and not NOISE.match(ln))


def split_articles(text, sequential=False):
    """Return {article_number: text}; keeps the first occurrence of each number.

    sequential=True (amending decrees): only N+1 after N starts a new article, so article headings
    inside quoted replacement text stay part of the amending article even when OCR lost the quote.
    """
    marks = list(ARTICLE.finditer(text))
    if sequential:
        kept, last = [], 0
        for m in marks:
            if int(m.group(1)) == last + 1:
                kept.append(m)
                last += 1
        marks = kept
    arts = {}
    for m, nxt in zip(marks, marks[1:] + [None]):
        n = int(m.group(1))
        body = text[m.start(): nxt.start() if nxt else len(text)].strip()
        arts.setdefault(n, body)
    return arts


def title_of(body):
    """'ARTÍCULO 4°. Frentes abandonados. En los...' -> 'Frentes abandonados'."""
    parts = re.split(r"\.\s+", body, maxsplit=2)
    if len(parts) > 2 and parts[1].strip():
        return parts[1][:80]
    # Fallback: OCR sometimes ends the title with a comma ("Ámbito de aplicación, Las…").
    m = re.match(r"\W*art[íi]culo\s+\d+\s*[°ºo]?\s*\.\s*([^.,:\n]{3,80}?)\s*[.,]", body, re.IGNORECASE)
    return m.group(1).strip() if m else ""


def pieces(body):
    """Split a long article on paragraph boundaries into <= MAX_CHARS pieces."""
    out, cur = [], ""
    for para in body.split("\n"):
        if cur and len(cur) + len(para) > MAX_CHARS:
            out.append(cur.strip())
            cur = ""
        cur += para + "\n"
    if cur.strip():
        out.append(cur.strip())
    return out


def amended_by(arts_944):
    """{1886 article: 944 article that rewrites it}, from 'Modificar el artículo N' and from the
    article headings inside the replacement text (covers whole-chapter rewrites)."""
    replaced = {}
    for n, body in arts_944.items():
        if not AMENDS.match(body):
            continue
        targets = {int(x) for x in MODIFIES.findall(body[:300])}
        rest = body.split("\n", 1)[1] if "\n" in body else ""
        targets |= {int(x) for x in NESTED.findall(rest)}
        for t in targets:
            replaced.setdefault(t, n)
    return replaced


def build_chunks(arts_1886, arts_944):
    replaced = amended_by(arts_944)  # 1886 article -> 944 article that rewrites it
    chunks = []
    for n, body in sorted(arts_1886.items()):
        if n in replaced:
            continue  # superseded: the 944 article carries the new full text
        for i, part in enumerate(pieces(body)):
            chunks.append({"id": f"1886-{n}-{i}", "decree": "1886/2015", "article": n,
                           "ref": f"Art. {n}, Dec. 1886/2015", "title": title_of(body), "text": part})
    for n, body in sorted(arts_944.items()):
        targets = sorted(k for k, v in replaced.items() if v == n)
        if len(targets) == 1:
            ref = f"Art. {targets[0]}, Dec. 1886/2015 (modificado por Art. {n}, Dec. 944/2022)"
        elif targets:
            ref = f"Arts. {targets[0]}-{targets[-1]}, Dec. 1886/2015 (modificados por Art. {n}, Dec. 944/2022)"
        else:
            ref = f"Art. {n}, Dec. 944/2022"
        # For a single-article rewrite, the useful title is the new article's, not "Modificar el artículo…".
        rest = body.split("\n", 1)[1] if "\n" in body else ""
        if len(targets) == 1:
            title = title_of(rest.lstrip("\"“ U"))
        else:  # chapter rewrite: use the line after the "CAPÍTULO …" heading
            m = re.search(r"(?im)cap[íi][tr]ulo[^\n]*\n([^\n]+)", rest)
            title = m.group(1).strip()[:80] if m else title_of(body)
        for i, part in enumerate(pieces(body)):
            chunks.append({"id": f"944-{n}-{i}", "decree": "944/2022", "article": n,
                           "ref": ref, "title": title, "text": part})
    return chunks, replaced


def norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip()


def ocr_report(clean, scanned):
    """Compare the scan's OCR layer with the official text, article by article."""
    rows = []
    for n in sorted(set(clean) & set(scanned)):
        # autojunk=False: the default ignores frequent characters (spaces) in long texts and
        # collapses the score. Capped at 4000 chars to keep huge articles (Art. 7) fast.
        a, b = norm(clean[n])[:4000], norm(scanned[n])[:4000]
        ratio = difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
        rows.append({"article": n, "similarity": round(ratio, 4)})
    avg = sum(r["similarity"] for r in rows) / len(rows) if rows else 0.0
    return {"articles_compared": len(rows), "mean_similarity": round(avg, 4),
            "articles_in_official": len(clean), "articles_found_in_scan": len(scanned), "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-embed", action="store_true")
    a = ap.parse_args()
    ensure_raw()
    arts_1886 = split_articles(pdf_text(RAW / "dec1886_funcionpublica.pdf"))
    arts_scan = split_articles(pdf_text(RAW / "dec1886_anm_scan.pdf"))
    arts_944 = split_articles(pdf_text(RAW / "dec944_2022_anm.pdf"), sequential=True)
    chunks, replaced = build_chunks(arts_1886, arts_944)
    report = ocr_report(arts_1886, arts_scan)
    OUT.mkdir(exist_ok=True)
    (OUT / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "ocr_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"1886: {len(arts_1886)} articles | 944: {len(arts_944)} articles | replaced: {replaced}")
    print(f"chunks: {len(chunks)} | OCR scan vs official: {report['articles_compared']} articles, "
          f"mean similarity {report['mean_similarity']:.1%}")
    if not a.no_embed:
        import rag  # deferred: needs Azure settings
        rag.build_index(chunks)
        print("index written to data/index.npy")


if __name__ == "__main__":
    main()
