"""Load the competition CSVs.

Column names are not known until the data is downloaded, so columns are resolved
by candidate names (case-insensitive). Adjust COLUMN_CANDIDATES once you have seen
Train.csv / Test.csv.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

COLUMN_CANDIDATES: dict[str, list[str]] = {
    "id": ["id", "question_id", "qid", "ID"],
    "question": ["question", "query", "prompt"],
    "context": ["context", "question_context", "scenario"],
    "sources": ["source_ids", "sources", "source_refs", "source_references", "references"],
    "domain": ["domain", "track", "category"],
    "case": ["case_id", "case", "case_pack"],
    "answer": ["answer", "reference_answer", "gold_answer"],
    "evidence": ["evidence", "supporting_evidence", "reference_evidence"],
}

SOURCE_ID_RE = re.compile(r"SRC_[0-9a-fA-F]+")


def resolve_columns(df: pd.DataFrame) -> dict[str, str | None]:
    lower = {c.lower(): c for c in df.columns}
    out: dict[str, str | None] = {}
    for key, cands in COLUMN_CANDIDATES.items():
        out[key] = next((lower[c.lower()] for c in cands if c.lower() in lower), None)
    return out


@dataclass
class Question:
    id: str
    question: str
    context: str = ""
    source_ids: list[str] = field(default_factory=list)
    domain: str = ""
    case: str = ""
    answer: str | None = None
    evidence: str | None = None


def load_questions(path: str | Path) -> list[Question]:
    df = pd.read_csv(path, dtype=str).fillna("")
    cols = resolve_columns(df)
    if not cols["id"] or not cols["question"]:
        raise ValueError(f"Could not find id/question columns in {path}: {list(df.columns)}")

    def get(row, key):
        c = cols[key]
        return row[c] if c else ""

    qs = []
    for _, row in df.iterrows():
        src_text = get(row, "sources")
        qs.append(
            Question(
                id=str(get(row, "id")).strip(),
                question=get(row, "question"),
                context=get(row, "context"),
                source_ids=SOURCE_ID_RE.findall(src_text) or [s.strip() for s in re.split(r"[;,|]", src_text) if s.strip()],
                domain=get(row, "domain"),
                case=get(row, "case"),
                answer=get(row, "answer") or None,
                evidence=get(row, "evidence") or None,
            )
        )
    return qs


def load_manifest(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str).fillna("")


def source_files(manifest: pd.DataFrame | None, sources_dir: str | Path) -> dict[str, tuple[Path, str]]:
    """Map source_id -> (file path, original file name used in citations).

    Manifest columns: Source_ID, File (e.g. 'sources/SRC_x__name.csv'), Original_File.
    The data dir is sources_dir.parent, because File already starts with 'sources/'.
    """
    sources_dir = Path(sources_dir)
    mapping: dict[str, tuple[Path, str]] = {}
    if manifest is not None and {"Source_ID", "File"} <= set(manifest.columns):
        for _, r in manifest.iterrows():
            p = sources_dir.parent / r["File"]
            if not p.exists() and p.suffix.lower() == ".zip" and p.with_suffix("").is_dir():
                p = p.with_suffix("")  # Kaggle unpacked this archive into a folder without the extension
            if p.exists():
                mapping[r["Source_ID"]] = (p, r.get("Original_File") or p.name.split("__", 1)[-1])
    if sources_dir.exists():
        for p in sources_dir.rglob("*"):
            m = SOURCE_ID_RE.match(p.name)
            if p.is_file() and m:
                mapping.setdefault(m.group(0), (p, p.name.split("__", 1)[-1]))
    return mapping


def extract_sources(data_dir: str | Path) -> int:
    """Extract SourceMaterials.zip into data/sources, checking names against SourceManifest.csv."""
    import zipfile

    data_dir = Path(data_dir)
    archive = data_dir / "SourceMaterials.zip"
    man = load_manifest(data_dir / "SourceManifest.csv")
    expected = set(man["File"])
    with zipfile.ZipFile(archive) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        unknown = set(names) - expected
        if unknown:
            raise ValueError(f"archive has files not in manifest: {sorted(unknown)[:5]}")
        for n in names:
            target = (data_dir / n).resolve()
            if not str(target).startswith(str(data_dir.resolve())):
                raise ValueError(f"unsafe path in archive: {n}")
        z.extractall(data_dir, members=names)
    return len(names)
