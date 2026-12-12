"""Cheap local proxy for the LLM-judge score, run on Train.csv.

The real judge scores per answer element: 0.8*correct + 0.2*correct*evidence.
Proxy here:
  correctness ~ numeric match (2% tolerance) if the reference has numbers, else token-F1 (>=0.5 -> 1, >=0.25 -> 0.5)
  evidence    ~ fraction of reference source IDs that we cited
It is only for A/B comparison between our own versions; do not read it as the leaderboard score.
"""
from __future__ import annotations

import re

from .data_io import SOURCE_ID_RE, Question
from .pipeline import Answer
from .retrieval import tokenize

NUM = re.compile(r"-?\d+(?:[.,]\d+)?")


def _nums(s: str) -> list[float]:
    return [float(x.replace(",", "")) for x in NUM.findall(s or "")]


def _f1(a: str, b: str) -> float:
    ta, tb = tokenize(a, stem=False), tokenize(b, stem=False)  # scorer unchanged, so runs stay comparable
    if not ta or not tb:
        return 0.0
    common = sum(min(ta.count(t), tb.count(t)) for t in set(ta))
    if common == 0:
        return 0.0
    p, r = common / len(ta), common / len(tb)
    return 2 * p * r / (p + r)


def correctness(pred: str, ref: str) -> float:
    rn = _nums(ref)
    if rn:
        pn = _nums(pred)
        hit = sum(any(abs(p - r) <= 0.02 * max(abs(r), 1e-9) for p in pn) for r in rn) / len(rn)
        return 1.0 if hit >= 0.99 else 0.5 if hit > 0 else 0.0
    f = _f1(pred, ref)
    return 1.0 if f >= 0.5 else 0.5 if f >= 0.25 else 0.0


FILE_RE = re.compile(r"[\w\-.]+\.(?:csv|xlsx|ods|geojson|gpkg|json|pdf|docx|txt|md|html|xml|gml|tif)", re.I)
CELL_RE = re.compile(r"\bcells?\s+([A-Z]{1,3}\d+(?::[A-Z]{1,3}\d+)?)")


def _ev_keys(text: str) -> set[str]:
    return {f.lower() for f in FILE_RE.findall(text)} | {"cell:" + c for c in CELL_RE.findall(text)} | set(SOURCE_ID_RE.findall(text))


def evidence_score(pred_ev: list[str], ref_ev: str) -> float:
    """Reference evidence cites original file names + cells, e.g. 'bus01.ods, sheet BUS01a, cell H23'."""
    ref = _ev_keys(ref_ev or "") - set(SOURCE_ID_RE.findall(ref_ev or ""))
    if not ref:
        return 1.0 if pred_ev else 0.0
    got = _ev_keys(" ".join(pred_ev))
    return len(ref & got) / len(ref)


def score(questions: list[Question], answers: list[Answer]) -> dict:
    by_id = {a.id: a for a in answers}
    rows = []
    for q in questions:
        if not q.answer:
            continue
        a = by_id.get(q.id)
        c = correctness(a.answer if a else "", q.answer)
        e = evidence_score(a.evidence if a else [], q.evidence or "")
        rows.append({"id": q.id, "domain": q.domain, "correct": c, "evidence": e, "score": 0.8 * c + 0.2 * c * e})
    by_dom: dict[str, list[float]] = {}
    for r in rows:
        by_dom.setdefault(r["domain"] or "all", []).append(r["score"])
    dom = {d: sum(v) / len(v) for d, v in by_dom.items()}
    return {"n": len(rows), "by_domain": dom, "overall": sum(dom.values()) / len(dom) if dom else 0.0, "rows": rows}
