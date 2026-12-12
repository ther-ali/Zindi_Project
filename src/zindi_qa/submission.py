"""Write the Markdown submission in the exact SampleSubmission.md / StarterNotebook format:

    # Submission

    ## <Test ID>

    <answer in natural English>

    ### Evidence
    - SRC_id | original locator | supported claim

Every Test ID exactly once, in Test.csv order. The answer must not contain a line starting with "## ".
"""
from __future__ import annotations

import re
from pathlib import Path

from .pipeline import Answer

FALLBACK_ANSWER = "The supplied sources do not provide enough information to answer this reliably."


def _clean_answer(text: str) -> str:
    text = (text or "").strip() or FALLBACK_ANSWER
    return re.sub(r"^#+\s*", "", text, flags=re.M)  # no headings inside answers


def _clean_evidence(e: str) -> str:
    return " ".join(str(e).split()).lstrip("- ")


def to_markdown(answers: list[Answer], order: list[str] | None = None) -> str:
    by_id = {}
    for a in answers:
        if a.id in by_id:
            raise ValueError(f"duplicate id {a.id}")
        by_id[a.id] = a
    order = order or [a.id for a in answers]
    chunks = ["# Submission\n"]
    for qid in order:
        a = by_id.get(qid) or Answer(qid, FALLBACK_ANSWER, [])
        ev = [_clean_evidence(e) for e in a.evidence if str(e).strip()]
        chunks.append(f"\n## {qid}\n\n{_clean_answer(a.answer)}\n\n### Evidence\n" + "\n".join("- " + e for e in ev) + "\n")
    text = "".join(chunks)
    assert re.findall(r"^## (.+)$", text, re.M) == order, "ID headings do not match expected order"
    return text


def write_submission(answers: list[Answer], path: str | Path, expected_ids: list[str] | None = None) -> Path:
    if expected_ids is not None:
        missing = set(expected_ids) - {a.id for a in answers}
        if missing:
            raise ValueError(f"{len(missing)} Test IDs missing, e.g. {sorted(missing)[:5]}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(to_markdown(answers, expected_ids), encoding="utf-8")
    return path


def validate_against_sample(sub_md: str | Path, sample_md: str | Path) -> list[str]:
    """Return a list of problems (empty = structurally OK vs SampleSubmission.md)."""
    sub, sample = Path(sub_md).read_text(encoding="utf-8"), Path(sample_md).read_text(encoding="utf-8")
    ids_sub = re.findall(r"^## (.+)$", sub, re.M)
    ids_sample = re.findall(r"^## (.+)$", sample, re.M)
    problems = []
    if not sub.startswith("# Submission"):
        problems.append("missing '# Submission' title")
    if ids_sub != ids_sample:
        problems.append(f"ID list/order differs: {len(ids_sub)} vs {len(ids_sample)} in sample")
    if sub.count("### Evidence") != len(ids_sample):
        problems.append("number of '### Evidence' sections differs")
    if "Write your answer here." in sub:
        problems.append("placeholder answers left in")
    return problems
