"""Turn source files into citable chunks.

Locators follow the style of the Train.csv reference evidence, using the ORIGINAL file name:
  "bus01.ods, sheet BUS01a, cell H23"          (spreadsheets: A1-style cell addresses in the chunk text)
  "tpo-trees.csv, row 14"                        (CSV: file line number, header = line 1)
  "report.pdf, page 12"
  "zones.geojson, feature 17 (reference=1912/A1)"
  "guide.docx, paragraphs 10-25"
Structured files are ALSO kept raw (grids / DataFrames / features) so deterministic tools
can compute on them instead of the LLM.

NOTE: some Contexts say "use numbers as visibly formatted" (ODS) and others "use stored cell values"
(XLSX). This parser reads stored values; display-format rounding is a TODO for the table tool.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

MAX_CHARS = 1500
MAX_JSON_BYTES = 50_000_000  # skip giant files for text indexing (e.g. 3D BAG); handle with spatial tools
ROWS_PER_CHUNK = 25


@dataclass
class Chunk:
    source_id: str
    locator: str
    text: str
    meta: dict = field(default_factory=dict)


def col_letter(j: int) -> str:
    s = ""
    j += 1
    while j:
        j, r = divmod(j - 1, 26)
        s = chr(65 + r) + s
    return s


def _split(text: str, size: int = MAX_CHARS) -> list[str]:
    text = text.strip()
    if len(text) <= size:
        return [text] if text else []
    parts, cur = [], ""
    for para in text.split("\n"):
        while len(para) > size:  # very long lines
            parts.append(para[:size])
            para = para[size:]
        if len(cur) + len(para) + 1 > size and cur:
            parts.append(cur)
            cur = ""
        cur += para + "\n"
    if cur.strip():
        parts.append(cur)
    return parts


def _clean(v) -> str:
    s = "" if v is None else str(v)
    return "" if s in ("nan", "NaT", "None") else s.strip()


def parse_pdf(sid: str, name: str, path: Path) -> list[Chunk]:
    from pypdf import PdfReader

    out = []
    for i, page in enumerate(PdfReader(str(path)).pages, start=1):
        for j, part in enumerate(_split(page.extract_text() or "")):
            out.append(Chunk(sid, f"{name}, page {i}" + (f" (part {j + 1})" if j else ""), part, {"page": i}))
    return out  # scanned PDFs return no text -> OCR later


def grid_chunks(sid: str, name: str, sheet: str, grid: pd.DataFrame) -> list[Chunk]:
    """grid = header=None DataFrame; row i / col j -> cell {col_letter(j)}{i+1}."""
    out = []
    lines = []
    for i, row in enumerate(grid.itertuples(index=False)):
        cells = [f"{col_letter(j)}{i + 1}={_clean(v)}" for j, v in enumerate(row) if _clean(v)]
        if cells:
            lines.append((i + 1, "; ".join(cells)))
    for k in range(0, len(lines), ROWS_PER_CHUNK):
        part = lines[k : k + ROWS_PER_CHUNK]
        text = f"[sheet {sheet}]\n" + "\n".join(t for _, t in part)
        loc = f"{name}, sheet {sheet}, rows {part[0][0]}-{part[-1][0]}"
        for piece in _split(text, MAX_CHARS * 2):
            out.append(Chunk(sid, loc, piece, {"kind": "sheet", "sheet": sheet}))
    return out


def parse_spreadsheet(sid: str, name: str, path: Path) -> tuple[list[Chunk], dict[str, pd.DataFrame]]:
    engine = "odf" if path.suffix.lower() == ".ods" else None
    sheets = pd.read_excel(path, sheet_name=None, header=None, dtype=object, engine=engine)
    chunks = []
    for sheet, grid in sheets.items():
        chunks += grid_chunks(sid, name, str(sheet), grid)
    return chunks, sheets


def parse_csv(sid: str, name: str, path: Path) -> tuple[list[Chunk], dict[str, pd.DataFrame]]:
    try:
        df = pd.read_csv(path, dtype=str, encoding_errors="replace", keep_default_na=False)
    except pd.errors.ParserError:  # ';' / tab separated, or ragged header lines
        df = pd.read_csv(path, dtype=str, encoding_errors="replace", keep_default_na=False, sep=None, engine="python")
    out = []
    header = ", ".join(map(str, df.columns))
    for start in range(0, max(len(df), 1), ROWS_PER_CHUNK):
        part = df.iloc[start : start + ROWS_PER_CHUNK]
        body = "\n".join(
            f"row {start + k + 2}: " + "; ".join(f"{c}={v}" for c, v in zip(df.columns, r) if _clean(v))
            for k, r in enumerate(part.itertuples(index=False))
        )
        loc = f"{name}, rows {start + 2}-{start + len(part) + 1}"
        for piece in _split(f"columns: {header}\n{body}", MAX_CHARS * 2):
            out.append(Chunk(sid, loc, piece, {"kind": "table"}))
    return out, {"csv": df}


def parse_docx(sid: str, name: str, path: Path) -> list[Chunk]:
    import docx

    paras = [p.text for p in docx.Document(str(path)).paragraphs]
    out, buf, start = [], [], 1
    for i, p in enumerate(paras, start=1):
        buf.append(p)
        if sum(map(len, buf)) > MAX_CHARS:
            out.append(Chunk(sid, f"{name}, paragraphs {start}-{i}", "\n".join(buf)))
            buf, start = [], i + 1
    if buf:
        out.append(Chunk(sid, f"{name}, paragraphs {start}-{len(paras)}", "\n".join(buf)))
    return out


def _feature_chunks(sid, name, feats) -> list[Chunk]:
    out = []
    for i, f in enumerate(feats):
        props = f.get("properties", {}) or {}
        key = next((f"{k}={props[k]}" for k in ("reference", "id", "name", "ref") if k in props), f"id={f.get('id', i)}")
        gtype = (f.get("geometry") or {}).get("type", "")
        txt = f"feature {i} ({key}) geometry={gtype}; " + "; ".join(f"properties.{k}={v}" for k, v in props.items())
        out.append(Chunk(sid, f"{name}, feature {i} ({key})", txt[:MAX_CHARS], {"kind": "feature"}))
    return out


def parse_json(sid: str, name: str, path: Path) -> tuple[list[Chunk], list[dict]]:
    if path.stat().st_size > MAX_JSON_BYTES:
        return [Chunk(sid, name, f"Large JSON file {name} ({path.stat().st_size // 1_000_000} MB); use spatial tools.")], []
    data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    feats = data.get("features") if isinstance(data, dict) else None
    if isinstance(feats, list) and feats and not all(isinstance(f, dict) for f in feats):
        feats = None
    if isinstance(data, list) and data and all(isinstance(r, dict) for r in data):  # list of records
        out = []
        for start in range(0, len(data), ROWS_PER_CHUNK):
            body = "\n".join(f"record {start + k}: " + json.dumps(r, ensure_ascii=False)[:600] for k, r in enumerate(data[start : start + ROWS_PER_CHUNK]))
            for piece in _split(body, MAX_CHARS * 2):
                out.append(Chunk(sid, f"{name}, records {start}-{min(start + ROWS_PER_CHUNK, len(data)) - 1}", piece, {"kind": "records"}))
        return out, data
    if feats is None:
        return [Chunk(sid, f"{name} (part {j + 1})", p) for j, p in enumerate(_split(json.dumps(data, ensure_ascii=False)[:300_000]))], []
    return _feature_chunks(sid, name, feats), feats


def parse_gpkg(sid: str, name: str, path: Path) -> tuple[list[Chunk], dict[str, pd.DataFrame]]:
    """GeoPackage = SQLite. Read attribute tables without GDAL (geometry blobs dropped for text)."""
    con = sqlite3.connect(str(path))
    try:
        layers = [r[0] for r in con.execute("select table_name from gpkg_contents")]
        tables, chunks = {}, []
        for layer in layers:
            df = pd.read_sql(f'select * from "{layer}"', con)
            geom_cols = [c for c in df.columns if df[c].map(lambda v: isinstance(v, (bytes, bytearray))).any()]
            df = df.drop(columns=geom_cols)
            tables[layer] = df
            for start in range(0, max(len(df), 1), ROWS_PER_CHUNK):
                part = df.iloc[start : start + ROWS_PER_CHUNK]
                body = "\n".join("; ".join(f"{layer}.{c}={v}" for c, v in zip(df.columns, r) if _clean(v)) for r in part.itertuples(index=False))
                for piece in _split(body, MAX_CHARS * 2):
                    chunks.append(Chunk(sid, f"{name}, layer {layer}, records {start + 1}-{start + len(part)}", piece, {"kind": "table"}))
        return chunks, tables
    finally:
        con.close()


def parse_text(sid: str, name: str, path: Path) -> list[Chunk]:
    import re

    from .tools import html_text, xml_text

    raw = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix.lower() in (".html", ".htm"):
        raw = html_text(raw)  # without <script>/<style>: pages used to start with kilobytes of JavaScript
    elif path.suffix.lower() in (".xml", ".xsd", ".gml"):
        raw = xml_text(raw)  # keeps attribute values
    return [Chunk(sid, f"{name} (part {j + 1})", t) for j, t in enumerate(_split(raw[:2_000_000]))]


@dataclass
class ParsedSource:
    source_id: str
    name: str
    path: Path
    chunks: list[Chunk]
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    features: list[dict] = field(default_factory=list)


def parse_source(sid: str, path: Path, name: str | None = None) -> ParsedSource:
    name = name or path.name.split("__", 1)[-1]
    ext = path.suffix.lower()
    try:
        if ext == ".pdf":
            return ParsedSource(sid, name, path, parse_pdf(sid, name, path))
        if ext in (".xlsx", ".xls", ".xlsm", ".ods"):
            ch, tabs = parse_spreadsheet(sid, name, path)
            return ParsedSource(sid, name, path, ch, tables=tabs)
        if ext == ".csv":
            ch, tabs = parse_csv(sid, name, path)
            return ParsedSource(sid, name, path, ch, tables=tabs)
        if ext == ".docx":
            return ParsedSource(sid, name, path, parse_docx(sid, name, path))
        if ext in (".json", ".geojson"):
            ch, feats = parse_json(sid, name, path)
            return ParsedSource(sid, name, path, ch, features=feats)
        if ext == ".sqlite":
            from . import tools

            if not tools._is_gpkg(path):  # a plain SQLite database: the agent's source card describes its tables
                return ParsedSource(sid, name, path, [Chunk(sid, name, f"[SQLite database {name}: read it with sql()/table()]")])
        if ext in (".gpkg", ".sqlite"):
            ch, tabs = parse_gpkg(sid, name, path)
            return ParsedSource(sid, name, path, ch, tables=tabs)
        if ext in (".txt", ".md", ".html", ".htm", ".xml", ".xsd", ".gml", ".ifc"):
            return ParsedSource(sid, name, path, parse_text(sid, name, path))
    except Exception as e:  # keep going; surface the failure as a chunk
        return ParsedSource(sid, name, path, [Chunk(sid, name, f"[parse error {type(e).__name__}: {e}]")])
    # .tif / .laz / .zip: the agent reads them with tools.py helpers (raster, points, table on zip members); .jpg needs vision
    return ParsedSource(sid, name, path, [Chunk(sid, name, f"[{ext} file {name}: needs a dedicated tool]")])
