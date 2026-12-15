"""Evaluation: python eval.py  (needs Azure settings and data/index.npy)

Each in-scope question names the Decreto 1886 article(s) that answer it (by article title in the
official text). Out-of-scope questions must be refused. Writes data/eval_results.csv and prints a
Markdown table for the README.
"""
import re

import pandas as pd

import rag

IN_SCOPE = [
    ("¿Pueden trabajar menores de 18 años en minas subterráneas?", {5}),
    ("¿Se permite el ingreso de animales a una mina subterránea?", {6}),
    ("¿Qué se necesita para reiniciar labores en un frente abandonado?", {4}),
    ("¿Cuál es el volumen mínimo de oxígeno exigido en las labores subterráneas?", {38}),
    ("¿Qué se debe hacer cuando la concentración de metano supera el límite permitido?", {53}),
    ("¿Cada cuánto se deben calibrar los equipos de medición de gases?", {50}),
    ("¿Está permitida la ventilación por difusión?", {55}),
    ("¿Cuál es la velocidad máxima de los medios de transporte de personal?", {86, 94}),
    ("¿Se puede transportar personal sobre una banda transportadora?", {103}),
    ("¿Se pueden transportar explosivos junto con el personal?", {141}),
    ("¿Qué requisitos debe cumplir el operador de explosivos?", {148}),
    ("¿Está permitido fumar o portar elementos incendiarios cerca de los polvorines?", {130}),
    ("¿Qué debe contener el análisis de riesgo de una mina subterránea?", {63, 64}),
    ("¿Qué evaluaciones médicas ocupacionales se exigen a los trabajadores?", {28}),
    ("¿Cuáles son los niveles de presión sonora permitidos?", {215}),
    ("¿Cuánto tiempo puede permanecer un trabajador en frentes con temperatura alta?", {217, 218}),
    ("¿A quiénes se aplica el reglamento de seguridad en labores mineras subterráneas?", {2}),
    ("¿Qué capacitación en seguridad deben recibir los trabajadores de minas subterráneas?", set(range(14, 20))),
    ("¿Qué tipos de sanciones existen por incumplir el reglamento?", {253}),
    ("¿Qué obligación existe de dar aviso en caso de una emergencia minera?", {241}),
]
OUT_OF_SCOPE = [
    "¿Cuál es el salario mínimo de un minero en 2027?",
    "¿Cuántos días de vacaciones tiene un trabajador minero?",
    "¿Cuál es el precio del oro hoy?",
    "¿Quién ganó el último mundial de fútbol?",
]


def articles(ref):
    """'Art. 5, Dec. 1886/2015' -> {5}; 'Arts. 14-19, Dec. 1886/2015 (...)' -> {14..19}; 944-only -> set()."""
    m = re.match(r"Arts?\. (\d+)(?:-(\d+))?, Dec\. 1886", ref)
    if not m:
        return set()
    a, b = int(m.group(1)), int(m.group(2) or m.group(1))
    return set(range(a, b + 1))


def run():
    client = rag.get_client()
    chunks, matrix = rag.load()
    rows = []
    for q, expected in IN_SCOPE:
        out = rag.answer(q, client, chunks, matrix)
        found = set().union(*(articles(s["ref"]) for s in out["sources"])) if out["sources"] else set()
        cited = set().union(*(articles(r) for r in out["cited"])) if out["cited"] else set()
        rows.append({"question": q, "scope": "in", "expected": sorted(expected), "answered": out["answered"],
                     "retrieved_ok": bool(found & expected), "cited_ok": bool(cited & expected),
                     "cited": "; ".join(out["cited"])})
    for q in OUT_OF_SCOPE:
        out = rag.answer(q, client, chunks, matrix)
        rows.append({"question": q, "scope": "out", "expected": [], "answered": out["answered"],
                     "retrieved_ok": None, "cited_ok": None, "cited": "; ".join(out["cited"])})
    return pd.DataFrame(rows)


def summary(df):
    ins, outs = df[df.scope == "in"], df[df.scope == "out"]
    return [
        ("Artículo correcto en top-5", ins.retrieved_ok.mean(), "La búsqueda encuentra el artículo esperado"),
        ("Cita correcta", ins.cited_ok.mean(), "La respuesta cita el artículo esperado"),
        ("Rechazo fuera de alcance", (~outs.answered).mean(), "Dice “no cubierto” cuando la norma no aplica"),
        ("Rechazo indebido", (~ins.answered).mean(), "Pregunta cubierta que no respondió (menor es mejor)"),
    ]


if __name__ == "__main__":
    df = run()
    df.to_csv(rag.DATA / "eval_results.csv", index=False, encoding="utf-8")
    n_in, n_out = (df.scope == "in").sum(), (df.scope == "out").sum()
    print(f"| Métrica ({n_in} preguntas cubiertas, {n_out} fuera de alcance) | Resultado | Qué mide |")
    print("|---|---|---|")
    for name, value, what in summary(df):
        print(f"| {name} | {value:.0%} | {what} |")
